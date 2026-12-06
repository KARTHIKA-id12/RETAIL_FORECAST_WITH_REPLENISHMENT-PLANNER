"""Agentic AI Inventory Assistant powered by a LangGraph ReAct Loop + RBAC-filtered LangChain Tools + Memory.

Graph topology (iterative multi-hop ReAct):
  guardrail_in -> reason_step --(tool call)--> act_step --(loop back)--> reason_step
                       |                                                     |
                    (blocked)                                         (final / max hops)
                       v                                                     v
                  guardrail_out <--------------------------------------- synthesize
                       |
                       v
                      END

Every tool call is filtered by server-side RBAC permissions and branch scope.
When the local Transformers LLM is ready, `reason_step` drives JSON Thought/Action/Args selection;
when the LLM is off or emits invalid JSON, deterministic intent planning guides the same ReAct loop.
"""
import json
import re
from typing import TypedDict

from . import config as C
from . import llm, planner
from .db import ChatMessage, Proposal, Transfer, audit
from .forecasting import get_forecast
from .guardrails import check_input, mask_pii
from .rag import store
from .security import PERMS
from .services import rows_with_forecast

MAX_REACT_HOPS = 3


def _branch(user, requested: str | None) -> str:
    if user.role == "staff":
        return user.branch
    return requested if requested in C.BRANCHES else "Delhi"


def _product(requested: str | None) -> str:
    if requested in C.PRODUCTS:
        return requested
    return "Headphones"


def t_stock(db, user, branch: str | None = None, product: str | None = None) -> str:
    target_branch = user.branch if user.role == "staff" else (branch if branch in C.BRANCHES else None)
    shortages, surpluses = [], []
    for r in rows_with_forecast(db):
        if target_branch and r["branch"] != target_branch:
            continue
        if product and r["product"] != product:
            continue
        n = planner.need(r["stock"], r["pending"], r["forecast"])
        sp = planner.spare(r["stock"], r["forecast"])
        if n > 0:
            shortages.append(f"{r['product']} at {r['branch']} short by {n} ({r['stock']} on hand, {r['pending']} inbound, forecast {r['forecast']})")
        elif sp > 0:
            surpluses.append(f"{r['product']} at {r['branch']} surplus {sp} ({r['stock']} on hand, forecast {r['forecast']})")
    parts = []
    if shortages:
        parts.append("Shortages: " + "; ".join(shortages) + ".")
    if surpluses:
        parts.append("Surplus: " + "; ".join(surpluses[:4]) + ".")
    return " ".join(parts) or "All products in scope are adequately covered with no shortages."


def t_forecast(db, user, product: str = "Headphones", branch: str = "Delhi") -> str:
    b = _branch(user, branch)
    p = _product(product)
    f = get_forecast(db, b, p)
    wape = f["metrics"].get("wape", 0.0)
    return (
        f"{p} at {b}: 7-day forecast {f['total']} units (model: {f['model']}, backtest WAPE {wape:.1f}%, "
        f"90% CI sum {sum(f['lower_bound'])}-{sum(f['upper_bound'])}). " + "; ".join(f["drivers"])
    )


def t_policy(db, user, query: str) -> list[dict]:
    return store().search(query, 3)


def t_costs(db, user) -> str:
    ts = db.query(Transfer).all()
    pend = db.query(Proposal).filter_by(status="pending").all()
    return (
        f"{len(ts)} actions executed, spend Rs {sum(t.cost for t in ts):,.0f}, "
        f"saved Rs {sum(t.saved for t in ts):,.0f} by transferring instead of buying. "
        f"Pending proposals projected spend Rs {sum(p.total_cost for p in pend):,.0f}. "
        f"A transfer costs Rs {C.TRANSFER_COST_PER_UNIT:.0f} per unit."
    )


def t_proposals(db, user) -> str:
    last = db.query(Proposal).order_by(Proposal.run_id.desc()).first()
    if not last:
        return "No replenishment proposals generated yet."
    rows = db.query(Proposal).filter(Proposal.run_id == last.run_id, Proposal.status != "superseded").all()
    lines = []
    for p in rows:
        if user.role == "staff" and user.branch not in (p.from_branch, p.to_branch):
            continue
        cost_txt = "" if user.role == "staff" else f" (cost Rs {p.total_cost:,.0f})"
        lines.append(f"[{p.status}] {p.type} {p.qty} {p.product} {p.from_branch} -> {p.to_branch}{cost_txt}")
    return f"Run #{last.run_id} proposals: " + ("; ".join(lines) if lines else "none in your branch scope.")


def t_simulate_what_if(db, user, product: str = "Headphones", branch: str = "Delhi", extra_uplift_pct: float = 20.0) -> str:
    b = _branch(user, branch)
    p = _product(product)
    f = get_forecast(db, b, p)
    rows = [r for r in rows_with_forecast(db) if r["branch"] == b and r["product"] == p]
    stock = rows[0]["stock"] if rows else 0
    pending = rows[0]["pending"] if rows else 0
    new_fc = int(round(f["total"] * (1.0 + extra_uplift_pct / 100.0)))
    new_need = planner.need(stock, pending, new_fc)
    return (
        f"What-if (+{extra_uplift_pct:.0f}% uplift on {p} at {b}): forecast rises from {f['total']} to {new_fc} units; "
        f"with {stock} on hand and {pending} inbound, net shortage becomes {new_need} units."
    )


# Allow-listed assistant tools, each bound to a required RBAC permission.
TOOLS = {
    "get_stock": ("dash", t_stock),
    "get_forecast": ("fc", t_forecast),
    "retrieve_policy": ("chat", t_policy),
    "get_costs": ("cost", t_costs),
    "get_proposals": ("dash", t_proposals),
    "simulate_what_if": ("fc", t_simulate_what_if),
}


def call_tool(name: str, db, user, **kw):
    perm, fn = TOOLS[name]
    if perm not in PERMS[user.role]:
        raise PermissionError(name)
    return fn(db, user, **kw)


def langchain_tools(db, user):
    """Role-filtered LangChain StructuredTool instances with explicit typed schemas."""
    from langchain_core.tools import StructuredTool

    def _stock(branch: str | None = None, product: str | None = None) -> str:
        return call_tool("get_stock", db, user, branch=branch, product=product)

    def _forecast(product: str = "Headphones", branch: str = "Delhi") -> str:
        return call_tool("get_forecast", db, user, product=product, branch=branch)

    def _policy(query: str) -> list[dict]:
        return call_tool("retrieve_policy", db, user, query=query)

    def _costs() -> str:
        return call_tool("get_costs", db, user)

    def _proposals() -> str:
        return call_tool("get_proposals", db, user)

    def _what_if(product: str = "Headphones", branch: str = "Delhi", extra_uplift_pct: float = 20.0) -> str:
        return call_tool("simulate_what_if", db, user, product=product, branch=branch, extra_uplift_pct=extra_uplift_pct)

    specs = {
        "get_stock": (_stock, "Get current inventory shortages and surpluses (args: branch, product)."),
        "get_forecast": (_forecast, "Get 7-day ML demand forecast, accuracy WAPE, and drivers (args: product, branch)."),
        "retrieve_policy": (_policy, "Retrieve retail inventory, transfer, supplier, and governance policies via vector RAG (args: query)."),
        "get_costs": (_costs, "Get executed spend, transfer savings, and pending projected cost (no args)."),
        "get_proposals": (_proposals, "List latest agent replenishment proposals and approval status (no args)."),
        "simulate_what_if": (_what_if, "Simulate extra demand uplift % on a product and branch (args: product, branch, extra_uplift_pct)."),
    }
    return [
        StructuredTool.from_function(func=fn, name=name, description=desc)
        for name, (fn, desc) in specs.items()
        if TOOLS[name][0] in PERMS[user.role]
    ]


def _recent_history(db, username: str, session_id: str, limit: int = 6) -> list[dict]:
    rows = (
        db.query(ChatMessage)
        .filter_by(username=username, session_id=session_id)
        .order_by(ChatMessage.id.desc())
        .limit(limit)
        .all()
    )
    return [{"role": r.role, "content": r.content} for r in reversed(rows)]


def _extract_entities(msg: str, history: list[dict], user) -> tuple[str, str, float | None]:
    text_pool = [msg] + [h["content"] for h in reversed(history) if h["role"] == "user"]
    branch = None
    product = None
    for txt in text_pool:
        low = txt.lower()
        if branch is None:
            branch = next((b for b in C.BRANCHES if b.lower() in low), None)
        if product is None:
            product = next((p for p in C.PRODUCTS if p.lower() in low or p.lower().rstrip("s") in low), None)
    if user.role == "staff":
        branch = user.branch
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", msg)
    pct = float(pct_match.group(1)) if pct_match else None
    return branch or "Delhi", product or "Headphones", pct


def _has_explicit_intent(msg: str) -> bool:
    m = msg.lower()
    return bool(re.search(
        r"cost|price|saving|spend|budget|expense|rs|₹|what[- ]?if|simulat|uplift|spike|if demand rises|"
        r"proposal|recommend|pending|approv|plan|policy|safety|supplier|lead time|moq|minimum|transfer|"
        r"purchase|buy|approval|why|rule|sla|short|low|stock|surplus|excess|inventory|cover|forecast|demand|event|model|wape|mae|accuracy|trend",
        m,
    ))


def _deterministic_queue(msg: str, branch: str, product: str, uplift_pct: float | None) -> list[dict]:
    m = msg.lower()
    calls: list[dict] = []
    if re.search(r"cost|price|saving|spend|budget|expense|rs|₹", m):
        calls.append({"tool": "get_costs", "args": {}, "thought": "User asked about costs/spend; checking cost ledger."})
    if re.search(r"what[- ]?if|simulat|uplift|spike|if demand rises", m):
        calls.append({"tool": "simulate_what_if", "args": {"product": product, "branch": branch, "extra_uplift_pct": uplift_pct or 25.0},
                      "thought": f"Simulating +{uplift_pct or 25:.0f}% demand scenario for {product} at {branch}."})
    if re.search(r"proposal|recommend|pending|approv|plan", m):
        calls.append({"tool": "get_proposals", "args": {}, "thought": "Checking current replenishment proposals."})
    if re.search(r"policy|safety|supplier|lead time|moq|minimum|transfer|purchase|buy|approval|why|rule|sla", m):
        calls.append({"tool": "retrieve_policy", "args": {"query": msg}, "thought": "Searching policy SOPs in ChromaDB vector RAG."})
    if re.search(r"short|low|stock|surplus|excess|inventory|cover", m):
        calls.append({"tool": "get_stock", "args": {"branch": branch if branch in msg.title() else None},
                      "thought": "Checking live inventory shortages and surplus across branches."})
    if re.search(r"forecast|demand|event|model|wape|mae|accuracy|trend", m):
        calls.append({"tool": "get_forecast", "args": {"product": product, "branch": branch},
                      "thought": f"Retrieving 7-day ML forecast and backtest accuracy for {product} at {branch}."})
    if not calls:
        calls.append({"tool": "get_forecast", "args": {"product": product, "branch": branch},
                      "thought": f"Fetching ML forecast for {product} at {branch}."})
        if any(w in m for w in ("delhi", "headphone", "short", "stock", "branch")):
            calls.append({"tool": "get_stock", "args": {"branch": branch}, "thought": f"Checking {branch} stock position."})
    seen, unique = set(), []
    for c in calls:
        if c["tool"] not in seen:
            seen.add(c["tool"])
            unique.append(c)
    return unique[:MAX_REACT_HOPS]


def _parse_llm_react_json(raw: str | None) -> dict | None:
    if not raw:
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and "action" in obj:
            return obj
    except Exception:
        return None
    return None


def _sanitize_args(tool_name: str, args: dict | None, branch: str, product: str, uplift_pct: float | None, msg: str, user) -> dict:
    a = dict(args or {})
    if tool_name == "get_stock":
        b = a.get("branch")
        if user.role == "staff":
            b = user.branch
        elif b not in C.BRANCHES:
            b = None
        p = a.get("product") if a.get("product") in C.PRODUCTS else None
        return {"branch": b, "product": p}
    if tool_name == "get_forecast":
        b = _branch(user, a.get("branch") or branch)
        p = _product(a.get("product") or product)
        return {"product": p, "branch": b}
    if tool_name == "retrieve_policy":
        q = str(a.get("query") or msg).strip()[:200]
        return {"query": q}
    if tool_name == "simulate_what_if":
        b = _branch(user, a.get("branch") or branch)
        p = _product(a.get("product") or product)
        try:
            pct = float(a.get("extra_uplift_pct") if a.get("extra_uplift_pct") is not None else (uplift_pct or 25.0))
        except (TypeError, ValueError):
            pct = uplift_pct or 25.0
        pct = max(1.0, min(200.0, pct))
        return {"product": p, "branch": b, "extra_uplift_pct": pct}
    return {}


class AssistantState(TypedDict, total=False):
    msg: str
    session_id: str
    history: list
    branch: str
    product: str
    uplift_pct: float | None
    hop: int
    next_call: dict | None
    done_reasoning: bool
    react_trace: list
    tools_used: list
    sources: list
    facts: list
    answer: str
    blocked: bool
    engine: str


def _run_assistant_graph(db, user, msg: str, session_id: str) -> dict:
    history = _recent_history(db, user.username, session_id)
    lc_tools = {t.name: t for t in langchain_tools(db, user)}

    def guardrail_in(s: AssistantState):
        ok, reason = check_input(s["msg"])
        if not ok:
            audit(db, user, "blocked: prompt injection guard", s["msg"][:200], False)
            return {"blocked": True, "tools_used": ["guardrail"], "sources": [], "answer": f"I can't act on that. {reason}"}
        branch, product, pct = _extract_entities(s["msg"], history, user)
        return {
            "blocked": False,
            "branch": branch,
            "product": product,
            "uplift_pct": pct,
            "history": history,
            "hop": 0,
            "done_reasoning": False,
            "react_trace": [],
        }

    def reason_step(s: AssistantState):
        hop = s.get("hop", 0)
        trace = list(s.get("react_trace", []))
        used = list(s.get("tools_used", []))

        # Hard RBAC check if staff explicitly asks for cost data
        if hop == 0 and re.search(r"cost|price|saving|spend|budget|expense|rs|₹", s["msg"].lower()) and "cost" not in PERMS[user.role]:
            audit(db, user, "blocked: assistant get_costs", s["msg"][:200], False)
            return {
                "blocked": True,
                "done_reasoning": True,
                "tools_used": used + ["rbac_check"],
                "sources": [],
                "answer": "Access denied. Cost data is visible to the Operations Manager and Finance users only.",
                "react_trace": trace + [{"hop": 1, "mode": "rbac-guard", "thought": "User requested restricted cost figures.", "action": "rbac_check", "args": {}, "observation": "403 Access denied"}],
            }

        if hop >= MAX_REACT_HOPS:
            return {"done_reasoning": True, "next_call": None}

        # Use native LLM ReAct tool-calling for open-ended queries (explicit multi-intent queries resolve in <1ms)
        llm_decision = None
        if llm.enabled() and llm.status()["ready"] and hop < MAX_REACT_HOPS and not _has_explicit_intent(s["msg"]):
            obs_txt = "; ".join(f"{r['action']}: {r['observation'][:120]}" for r in trace) or "none"
            allowed_names = ", ".join(lc_tools.keys())
            sys_p = (
                f"Pick one tool from [{allowed_names}] or 'final'. "
                'Reply ONLY JSON: {"thought":"short","action":"tool_or_final","args":{}}'
            )
            usr_p = f"Q: {s['msg']}\nDefaults: branch={s['branch']}, product={s['product']}\nObs: {obs_txt}"
            raw = llm.plan_tools(sys_p, usr_p, max_tokens=45)
            parsed = _parse_llm_react_json(raw)
            if parsed:
                act = str(parsed.get("action", "")).strip()
                thought = str(parsed.get("thought") or "Planning next step with LLM.").strip()[:200]
                if act == "final" and trace:
                    return {
                        "done_reasoning": True,
                        "next_call": None,
                        "react_trace": trace + [{"hop": hop + 1, "mode": "llm-react", "thought": thought, "action": "final", "args": {}, "observation": "Ready to synthesize answer."}],
                    }
                if act in TOOLS and act not in used:
                    llm_decision = {
                        "tool": act,
                        "args": _sanitize_args(act, parsed.get("args"), s["branch"], s["product"], s.get("uplift_pct"), s["msg"], user),
                        "thought": thought,
                        "mode": "llm-react",
                    }

        if llm_decision is not None:
            return {"done_reasoning": False, "next_call": llm_decision}

        # Deterministic ReAct fallback for remaining intents (or when LLM is off/warming up)
        queue = _deterministic_queue(s["msg"], s["branch"], s["product"], s.get("uplift_pct"))
        pending = [c for c in queue if c["tool"] not in used]
        if not pending:
            return {"done_reasoning": True, "next_call": None}
        nxt = dict(pending[0])
        nxt["mode"] = "deterministic-react"
        return {"done_reasoning": False, "next_call": nxt}

    def act_step(s: AssistantState):
        call = s.get("next_call")
        if not call:
            return {"done_reasoning": True}
        name = call["tool"]
        args = call.get("args", {})
        mode = call.get("mode", "deterministic-react")
        thought = call.get("thought", f"Calling {name}")
        used = list(s.get("tools_used", []))
        sources = list(s.get("sources", []))
        facts = list(s.get("facts", []))
        trace = list(s.get("react_trace", []))
        hop = s.get("hop", 0) + 1

        perm = TOOLS[name][0]
        if perm not in PERMS[user.role]:
            audit(db, user, f"blocked: assistant {name}", s["msg"][:200], False)
            return {
                "blocked": True,
                "done_reasoning": True,
                "tools_used": used + ["rbac_check"],
                "sources": [],
                "answer": "Access denied. Cost data is visible to the Operations Manager and Finance users only."
                if name == "get_costs" else f"Access denied: your role cannot use {name}.",
                "react_trace": trace + [{"hop": hop, "mode": mode, "thought": thought, "action": name, "args": args, "observation": "403 Access denied"}],
            }

        res = lc_tools[name].invoke(args) if name in lc_tools else call_tool(name, db, user, **args)
        used.append(name)
        if name == "retrieve_policy":
            for doc in res:
                sources.append(doc["source"])
            obs = " ".join(f"[{d['source']}] {d['text']}" for d in res) or "No matching policy found."
        else:
            obs = str(res)
        facts.append(obs)
        trace.append({
            "hop": hop,
            "mode": mode,
            "thought": thought,
            "action": name,
            "args": args,
            "observation": obs[:320],
        })
        return {
            "hop": hop,
            "tools_used": used,
            "sources": sorted(set(sources)),
            "facts": facts,
            "react_trace": trace,
            "next_call": None,
        }

    def synthesize_node(s: AssistantState):
        combined_facts = "\n".join(s.get("facts", []))
        hist_snippet = "\n".join(f"{h['role']}: {h['content']}" for h in s.get("history", [])[-4:])
        q = f"Conversation:\n{hist_snippet}\nCurrent question: {s['msg']}" if hist_snippet else s["msg"]
        written, ok = llm.synthesize(q, combined_facts)
        used = list(s.get("tools_used", []))
        if ok and written:
            used.append("llm: " + llm.C.LLM_MODEL.split("/")[-1])
            ans = written
        else:
            ans = " ".join(s.get("facts", []))
        return {"answer": ans, "tools_used": used}

    def guardrail_out(s: AssistantState):
        ans = mask_pii(s.get("answer", ""))
        trace = s.get("react_trace", [])
        db.add(ChatMessage(session_id=session_id, username=user.username, role="user", content=s["msg"]))
        db.add(ChatMessage(
            session_id=session_id,
            username=user.username,
            role="assistant",
            content=ans,
            tools_json=json.dumps(s.get("tools_used", [])),
            sources_json=json.dumps(s.get("sources", [])),
            trace_json=json.dumps(trace),
            blocked=bool(s.get("blocked", False)),
        ))
        if not s.get("blocked", False):
            audit(db, user, "assistant question", s["msg"][:200])
        else:
            db.commit()
        return {"answer": ans}

    init: AssistantState = {
        "msg": msg, "session_id": session_id, "blocked": False,
        "tools_used": [], "sources": [], "facts": [], "react_trace": [], "hop": 0,
    }
    try:
        from langgraph.graph import END, StateGraph

        g = StateGraph(AssistantState)
        g.add_node("guardrail_in", guardrail_in)
        g.add_node("reason_step", reason_step)
        g.add_node("act_step", act_step)
        g.add_node("synthesize", synthesize_node)
        g.add_node("guardrail_out", guardrail_out)

        g.set_entry_point("guardrail_in")
        g.add_conditional_edges(
            "guardrail_in",
            lambda s: "guardrail_out" if s.get("blocked") else "reason_step",
            {"guardrail_out": "guardrail_out", "reason_step": "reason_step"},
        )
        g.add_conditional_edges(
            "reason_step",
            lambda s: "guardrail_out" if s.get("blocked") else ("synthesize" if s.get("done_reasoning") or not s.get("next_call") else "act_step"),
            {"guardrail_out": "guardrail_out", "synthesize": "synthesize", "act_step": "act_step"},
        )
        g.add_conditional_edges(
            "act_step",
            lambda s: "guardrail_out" if s.get("blocked") else "reason_step",
            {"guardrail_out": "guardrail_out", "reason_step": "reason_step"},
        )
        g.add_edge("synthesize", "guardrail_out")
        g.add_edge("guardrail_out", END)
        out = g.compile().invoke(init)
        engine = "langgraph-react"
    except ImportError:
        s = {**init, **guardrail_in(init)}
        while not s.get("blocked"):
            s = {**s, **reason_step(s)}
            if s.get("blocked") or s.get("done_reasoning") or not s.get("next_call"):
                break
            s = {**s, **act_step(s)}
        if not s.get("blocked"):
            s = {**s, **synthesize_node(s)}
        out = {**s, **guardrail_out(s)}
        engine = "sequential-react"

    return {
        "answer": out["answer"],
        "tools": out.get("tools_used", []),
        "sources": out.get("sources", []),
        "react_trace": out.get("react_trace", []),
        "blocked": bool(out.get("blocked", False)),
        "engine": engine,
        "session_id": session_id,
    }


def answer(db, user, msg: str, session_id: str = "default") -> dict:
    return _run_assistant_graph(db, user, msg, session_id=session_id)


def history_for_user(db, user, session_id: str = "default", limit: int = 30) -> list[dict]:
    rows = (
        db.query(ChatMessage)
        .filter_by(username=user.username, session_id=session_id)
        .order_by(ChatMessage.id.asc())
        .limit(limit)
        .all()
    )
    return [
        {
            "role": r.role,
            "content": r.content,
            "tools": json.loads(r.tools_json or "[]"),
            "sources": json.loads(r.sources_json or "[]"),
            "react_trace": json.loads(r.trace_json or "[]"),
            "blocked": r.blocked,
            "ts": r.created_at.isoformat(),
        }
        for r in rows
    ]
