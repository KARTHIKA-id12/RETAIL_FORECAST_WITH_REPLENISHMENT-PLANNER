"""Replenishment agent. LangGraph orchestrates the steps; if langgraph is missing the same nodes run in order.

The graph ends by saving proposals as 'pending'. Nothing touches inventory until a manager approves
(human-in-the-loop gate in POST /proposals/{id}/decision)."""
from typing import TypedDict

from . import planner
from .db import Proposal, audit, now
from .services import cost_map, invalidate_pending, inventory_rows
from .forecasting import get_forecast
from . import llm
from .rag import store


class AgentState(TypedDict, total=False):
    rows: list
    shortages: list
    surplus: list
    proposals: list
    trace: list


def _t(s, step, detail):
    return {"trace": s.get("trace", []) + [{"step": step, "detail": detail}]}


def build_nodes(db):
    def collect_data(s):
        rows = inventory_rows(db)
        return {"rows": rows, **_t(s, "collect_data", f"{len(rows)} product-branch rows loaded with pending deliveries")}

    def forecast_demand(s):
        rows = [dict(r, forecast=get_forecast(db, r["branch"], r["product"])["total"]) for r in s["rows"]]
        return {"rows": rows, **_t(s, "forecast_demand", "7-day demand forecast computed for every branch")}

    def compare_stock(s):
        gap = [r for r in s["rows"] if r["stock"] < planner.target(r["forecast"])]
        return _t(s, "compare_stock", f"{len(gap)} rows have on-hand stock below forecast plus safety buffer")

    def identify_imbalance(s):
        sp = [r for r in s["rows"] if planner.spare(r["stock"], r["forecast"]) > 0]
        return {"surplus": sp, **_t(s, "identify_imbalance", f"{len(sp)} rows hold stock above their safety target")}

    def check_deliveries(s):
        sh = [r for r in s["rows"] if planner.need(r["stock"], r["pending"], r["forecast"]) > 0]
        return {"shortages": sh, **_t(s, "check_deliveries", f"{len(sh)} shortages remain after counting pending deliveries")}

    def decide(s):
        props = planner.build_plan(s["rows"], cost_map(db))
        n_t = sum(p["type"] == "transfer" for p in props)
        return {"proposals": props, **_t(s, "decide", f"{n_t} transfers and {len(props) - n_t} purchases proposed" if props else "No action needed")}

    def explain(s):
        props, by_llm = [], 0
        for p in s["proposals"]:
            docs = store().search(f"{p['type']} transfer purchase policy safety stock supplier minimum", 2)
            srcs = sorted({d["source"] for d in docs})
            written = llm.explain("Explain this proposal to a manager.", p["reason"])  # None -> rule-based text
            by_llm += bool(written)
            reason = (written or p["reason"]) + (f" Policy basis: {', '.join(srcs)}." if srcs else "")
            props.append(dict(p, reason=reason))
        who = f"{llm.C.LLM_MODEL.split('/')[-1]} wrote {by_llm} of {len(props)}" if by_llm else "rule-based text"
        return {"proposals": props, **_t(s, "explain", f"Reasons written from data and policy documents ({who})")}

    return [collect_data, forecast_demand, compare_stock, identify_imbalance, check_deliveries, decide, explain]


def _run(nodes, state):
    try:
        from langgraph.graph import END, StateGraph
        g = StateGraph(AgentState)
        for fn in nodes:
            g.add_node(fn.__name__, fn)
        g.set_entry_point(nodes[0].__name__)
        for a, b in zip(nodes[:-1], nodes[1:-1]):
            g.add_edge(a.__name__, b.__name__)
        g.add_conditional_edges("decide", lambda s: "explain" if s.get("proposals") else END,
                                {"explain": "explain", END: END})
        g.add_edge("explain", END)
        return g.compile().invoke(state), "langgraph"
    except ImportError:
        for fn in nodes:
            state = {**state, **fn(state)}
            if fn.__name__ == "decide" and not state.get("proposals"):
                break
        return state, "sequential"


def run_agent(db, user):
    last = db.query(Proposal).order_by(Proposal.run_id.desc()).first()
    run_id = (last.run_id if last else 0) + 1
    invalidate_pending(db)
    state, engine = _run(build_nodes(db), {"trace": []})
    saved = []
    for p in state.get("proposals", []):
        row = Proposal(run_id=run_id, status="pending", created_at=now(), **p)
        db.add(row)
        saved.append(row)
    db.commit()
    audit(db, user, "agent run", f"run {run_id}: {len(saved)} proposals via {engine}")
    return {"run_id": run_id, "engine": engine, "trace": state["trace"], "proposals": saved}
