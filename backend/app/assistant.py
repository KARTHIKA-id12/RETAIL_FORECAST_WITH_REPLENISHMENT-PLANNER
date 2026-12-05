"""AI inventory assistant. Tools are allow-listed per role; the LLM only phrases facts the tools return."""
import re

from . import config as C
from . import planner
from .db import Transfer, audit
from .forecasting import get_forecast
from .guardrails import mask_pii
from . import llm
from .rag import store
from .security import PERMS
from .services import rows_with_forecast


def _branch(user, requested):
    return user.branch if user.role == "staff" else requested


def t_stock(db, user, branch=None):
    out = []
    for r in rows_with_forecast(db):
        if user.role == "staff" and r["branch"] != user.branch:
            continue
        if branch and r["branch"] != branch:
            continue
        n = planner.need(r["stock"], r["pending"], r["forecast"])
        if n:
            out.append(f"{r['product']} at {r['branch']} is short by {n} units ({r['stock']} on hand, {r['pending']} inbound, forecast {r['forecast']})")
    return out


def t_forecast(db, user, product, branch):
    f = get_forecast(db, _branch(user, branch), product)
    return f"{product} at {f['branch']}: 7-day forecast {f['total']} units ({f['model']}). " + "; ".join(f["drivers"])


def t_policy(db, user, query):
    return store().search(query, 2)


def t_costs(db, user):
    ts = db.query(Transfer).all()
    return (f"{len(ts)} actions executed, spend Rs {sum(t.cost for t in ts):,.0f}, saved Rs {sum(t.saved for t in ts):,.0f} "
            f"by transferring instead of buying. A transfer costs about Rs {C.TRANSFER_COST_PER_UNIT:.0f} a unit.")


# Only these tools exist for the assistant, each tied to a permission.
TOOLS = {"get_stock": ("dash", t_stock), "get_forecast": ("fc", t_forecast),
         "retrieve_policy": ("chat", t_policy), "get_costs": ("cost", t_costs)}


def call_tool(name, db, user, **kw):
    perm, fn = TOOLS[name]
    if perm not in PERMS[user.role]:
        raise PermissionError(name)
    return fn(db, user, **kw)


def langchain_tools(db, user):
    """Role-filtered LangChain tools, ready for model.bind_tools(...) when an LLM drives the loop."""
    from langchain_core.tools import StructuredTool
    return [StructuredTool.from_function(func=lambda _n=n, **kw: call_tool(_n, db, user, **kw), name=n,
                                         description=f"Approved inventory tool: {n}")
            for n, (perm, _) in TOOLS.items() if perm in PERMS[user.role]]


def answer(db, user, msg):
    m = msg.lower()
    branch = next((b for b in C.BRANCHES if b.lower() in m), user.branch or "Delhi")
    product = next((p for p in C.PRODUCTS if p.lower() in m or p.lower().rstrip("s") in m), "Headphones")
    tools, sources, facts = [], [], ""
    try:
        if re.search(r"cost|price|saving|spend|budget", m):
            tools.append("rbac_check")
            if "cost" not in PERMS[user.role]:
                audit(db, user, "blocked: assistant cost question", msg, False)
                return {"answer": "Access denied. Cost data is visible to the Operations Manager and Finance users only.",
                        "tools": tools, "sources": [], "blocked": True}
            tools.append("get_costs"); facts = call_tool("get_costs", db, user)
        elif re.search(r"policy|safety|supplier|lead time|moq|minimum|transfer|purchase|buy|approval|why", m):
            docs = call_tool("retrieve_policy", db, user, query=msg)
            tools.append("retrieve_policy"); sources = sorted({d["source"] for d in docs})
            facts = " ".join(d["text"].replace("\n", " ") for d in docs) or "No matching policy found."
        elif re.search(r"short|low|stock|surplus|excess", m):
            lines = call_tool("get_stock", db, user, branch=branch if user.role == "staff" else None)
            tools.append("get_stock"); facts = ". ".join(lines) or "No shortages right now."
        else:
            tools.append("get_forecast"); facts = call_tool("get_forecast", db, user, product=product, branch=branch)
    except PermissionError as e:
        return {"answer": "Access denied for this request.", "tools": ["rbac_check"], "sources": [], "blocked": True}
    written = llm.explain(msg, facts)
    if written:
        tools.append("llm: " + llm.C.LLM_MODEL.split("/")[-1])
    audit(db, user, "assistant question", msg[:200])
    return {"answer": mask_pii(written or facts), "tools": tools, "sources": sources, "blocked": False}
