"""Agentic Replenishment Workflow powered by LangGraph.

Graph topology:
  collect_data -> forecast_demand -> analyze_risk -> check_deliveries
    -> optimize_replenishment --(if proposals)--> retrieve_policies
    -> synthesize_reasoning -> verify_grounding
    --(retry if ungrounded & retries < 1)--> synthesize_reasoning
    --(else)--> END

All quantities come strictly from deterministic rules in planner.py.
Every proposal is saved as 'pending' and requires Operations Manager approval.
"""
import json
from typing import TypedDict

from . import llm, planner
from .db import AgentRun, Proposal, audit, now
from .forecasting import get_forecast
from .guardrails import mask_pii
from .rag import store
from .services import cost_map, invalidate_pending, inventory_rows


class AgentState(TypedDict, total=False):
    rows: list
    shortages: list
    surplus: list
    critical_risks: list
    proposals: list
    policy_docs: dict
    executive_summary: str
    trace: list
    retry_count: int
    grounding_ok: bool
    strict_prompt: bool
    llm_count: int


def _t(s: dict, step: str, detail: str) -> dict:
    return {"trace": s.get("trace", []) + [{"step": step, "detail": detail}]}


def build_nodes(db):
    def collect_data(s):
        rows = inventory_rows(db)
        return {"rows": rows, **_t(s, "collect_data", f"{len(rows)} product-branch inventory rows loaded")}

    def forecast_demand(s):
        rows = []
        models = set()
        for r in s["rows"]:
            fc = get_forecast(db, r["branch"], r["product"])
            models.add(fc["model"])
            avg_daily = max(fc["total"] / 7.0, 0.1)
            cover_days = round((r["stock"] + r["pending"]) / avg_daily, 1)
            rows.append(dict(
                r,
                forecast=fc["total"],
                fc_model=fc["model"],
                wape=fc["metrics"].get("wape", 0.0),
                cover_days=cover_days,
            ))
        return {
            "rows": rows,
            **_t(s, "forecast_demand", f"7-day ML forecasts computed ({', '.join(sorted(models))})"),
        }

    def analyze_risk(s):
        gap = [r for r in s["rows"] if r["stock"] < planner.target(r["forecast"])]
        critical = [f"{r['product']}@{r['branch']} ({r['cover_days']}d cover)" for r in gap if r["cover_days"] < 3.0]
        sp = [r for r in s["rows"] if planner.spare(r["stock"], r["forecast"]) > 0]
        detail = f"{len(gap)} below safety target, {len(critical)} critical (<3d cover), {len(sp)} surplus rows"
        return {"surplus": sp, "critical_risks": critical, **_t(s, "analyze_risk", detail)}

    def check_deliveries(s):
        sh = [r for r in s["rows"] if planner.need(r["stock"], r["pending"], r["forecast"]) > 0]
        return {
            "shortages": sh,
            **_t(s, "check_deliveries", f"{len(sh)} net shortages remain after subtracting inbound pending stock"),
        }

    def optimize_replenishment(s):
        props = planner.build_plan(s["rows"], cost_map(db))
        n_t = sum(p["type"] == "transfer" for p in props)
        n_p = len(props) - n_t
        detail = f"{n_t} transfers and {n_p} purchase orders proposed" if props else "All branches covered; no action needed"
        return {"proposals": props, **_t(s, "optimize_replenishment", detail)}

    def retrieve_policies(s):
        st = store()
        policy_docs = {}
        for p in s.get("proposals", []):
            q = (
                f"{p['type']} replenishment {p['product']} safety stock 10% "
                f"transfer cost 25% supplier lead time MOQ 50"
            )
            docs = st.search(q, 2)
            key = f"{p['product']}|{p['type']}|{p['from_branch']}|{p['to_branch']}"
            policy_docs[key] = docs
        all_srcs = sorted({d["source"] for docs in policy_docs.values() for d in docs})
        return {
            "policy_docs": policy_docs,
            **_t(s, "retrieve_policies", f"Retrieved policy basis via {st.backend}: {', '.join(all_srcs) or 'none'}"),
        }

    def synthesize_reasoning(s):
        strict = s.get("strict_prompt", False)
        sys_prompt = llm.SYSTEM + (
            " STRICT MODE: Use ONLY exact numbers present in Facts; do not calculate or estimate new numbers."
            if strict else ""
        )
        props, by_llm = [], 0
        for idx, p in enumerate(s.get("proposals", [])):
            key = f"{p['product']}|{p['type']}|{p['from_branch']}|{p['to_branch']}"
            docs = s.get("policy_docs", {}).get(key, [])
            srcs = sorted({d["source"] for d in docs})
            policy_ctx = " ".join(d["text"] for d in docs)[:350]
            base_reason = p.get("base_reason") or p["reason"]
            facts = f"{base_reason} Policy excerpts: {policy_ctx}" if policy_ctx else base_reason
            written, ok = (None, False)
            if idx < 2:
                written, ok = llm.synthesize(
                    "Explain this replenishment proposal clearly to a manager.",
                    facts,
                    system_prompt=sys_prompt,
                    max_tokens=75,
                    retry_on_ungrounded=strict,
                )
            if ok and written:
                by_llm += 1
            reason_text = (written if ok and written else base_reason) + (f" Policy basis: {', '.join(srcs)}." if srcs else "")
            props.append({**p, "base_reason": base_reason, "reason": mask_pii(reason_text), "llm_written": bool(ok and written)})

        total_cost = sum(p["total_cost"] for p in props)
        total_saved = sum(p["saved"] for p in props)
        n_t = sum(p["type"] == "transfer" for p in props)
        n_p = len(props) - n_t
        exec_facts = (
            f"{len(props)} proposals generated: {n_t} inter-branch transfers and {n_p} supplier purchases. "
            f"Total projected cost Rs {total_cost:,.0f}, estimated transfer savings Rs {total_saved:,.0f}. "
            f"Critical risks flagged: {len(s.get('critical_risks', []))}."
        )
        exec_written, exec_ok = llm.synthesize(
            "Summarize this replenishment run for the Operations Manager in two concise sentences.",
            exec_facts,
            system_prompt=sys_prompt,
            max_tokens=75,
            retry_on_ungrounded=strict,
        )
        summary_text = mask_pii(exec_written if exec_ok and exec_written else exec_facts)
        who = f"{llm.C.LLM_MODEL.split('/')[-1]} wrote {by_llm}/{len(props)}" if by_llm else "deterministic policy synthesis"
        return {
            "proposals": props,
            "executive_summary": summary_text,
            "llm_count": by_llm,
            **_t(s, "synthesize_reasoning", f"Generated explanations and executive summary ({who})"),
        }

    def verify_grounding(s):
        bad = 0
        cleaned = []
        for p in s.get("proposals", []):
            base = p.get("base_reason") or p["reason"]
            if p.get("llm_written") and not llm.numbers_grounded(p["reason"], base):
                bad += 1
                cleaned.append({**p, "reason": base})
            else:
                cleaned.append(p)
        retries = s.get("retry_count", 0)
        if bad > 0 and retries < 1 and llm.enabled() and llm.status()["ready"]:
            return {
                "retry_count": retries + 1,
                "strict_prompt": True,
                "grounding_ok": False,
                **_t(s, "verify_grounding", f"Detected {bad} ungrounded number(s); retrying synthesis with strict guardrails"),
            }
        final_props = []
        for p in cleaned:
            item = dict(p)
            item.pop("base_reason", None)
            item.pop("llm_written", None)
            final_props.append(item)
        return {
            "proposals": final_props,
            "grounding_ok": bad == 0,
            **_t(s, "verify_grounding", f"Verified numeric grounding across {len(final_props)} proposals (0 ungrounded)"),
        }

    return {
        "collect_data": collect_data,
        "forecast_demand": forecast_demand,
        "analyze_risk": analyze_risk,
        "check_deliveries": check_deliveries,
        "optimize_replenishment": optimize_replenishment,
        "retrieve_policies": retrieve_policies,
        "synthesize_reasoning": synthesize_reasoning,
        "verify_grounding": verify_grounding,
    }


def _run(nodes: dict, state: dict):
    try:
        from langgraph.graph import END, StateGraph

        g = StateGraph(AgentState)
        for name, fn in nodes.items():
            g.add_node(name, fn)
        g.set_entry_point("collect_data")
        g.add_edge("collect_data", "forecast_demand")
        g.add_edge("forecast_demand", "analyze_risk")
        g.add_edge("analyze_risk", "check_deliveries")
        g.add_edge("check_deliveries", "optimize_replenishment")
        g.add_conditional_edges(
            "optimize_replenishment",
            lambda s: "retrieve_policies" if s.get("proposals") else END,
            {"retrieve_policies": "retrieve_policies", END: END},
        )
        g.add_edge("retrieve_policies", "synthesize_reasoning")
        g.add_edge("synthesize_reasoning", "verify_grounding")
        g.add_conditional_edges(
            "verify_grounding",
            lambda s: "synthesize_reasoning" if (not s.get("grounding_ok", True) and s.get("retry_count", 0) <= 1) else END,
            {"synthesize_reasoning": "synthesize_reasoning", END: END},
        )
        return g.compile().invoke(state), "langgraph"
    except ImportError:
        order = ["collect_data", "forecast_demand", "analyze_risk", "check_deliveries", "optimize_replenishment"]
        for k in order:
            state = {**state, **nodes[k](state)}
        if state.get("proposals"):
            state = {**state, **nodes["retrieve_policies"](state)}
            state = {**state, **nodes["synthesize_reasoning"](state)}
            state = {**state, **nodes["verify_grounding"](state)}
        return state, "sequential"


def run_agent(db, user):
    last = db.query(Proposal).order_by(Proposal.run_id.desc()).first()
    run_id = (last.run_id if last else 0) + 1
    invalidate_pending(db)
    state, engine = _run(build_nodes(db), {"trace": [], "retry_count": 0, "grounding_ok": True})
    saved = []
    for p in state.get("proposals", []):
        clean = {k: v for k, v in p.items() if k in {"product", "type", "from_branch", "to_branch", "qty", "unit_cost", "total_cost", "saved", "reason"}}
        row = Proposal(run_id=run_id, status="pending", created_at=now(), **clean)
        db.add(row)
        saved.append(row)

    st = store()
    n_t = sum(p.type == "transfer" for p in saved)
    n_p = len(saved) - n_t
    exec_sum = state.get("executive_summary") or "All branches are adequately covered; no replenishment actions required."
    db.add(AgentRun(
        run_id=run_id,
        engine=engine,
        llm_model=llm.C.LLM_MODEL if llm.enabled() else "rules-only",
        rag_backend=st.backend,
        proposals_count=len(saved),
        transfers_count=n_t,
        purchases_count=n_p,
        total_cost=sum(p.total_cost for p in saved),
        total_saved=sum(p.saved for p in saved),
        executive_summary=exec_sum,
        trace_json=json.dumps(state.get("trace", [])),
        created_by=getattr(user, "username", "system"),
    ))
    db.commit()
    audit(db, user, "agent run", f"run {run_id}: {len(saved)} proposals via {engine} ({st.backend})")
    return {
        "run_id": run_id,
        "engine": engine,
        "rag_backend": st.backend,
        "executive_summary": exec_sum,
        "trace": state.get("trace", []),
        "proposals": saved,
    }
