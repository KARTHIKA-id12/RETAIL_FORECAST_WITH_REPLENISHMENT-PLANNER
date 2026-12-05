"""FastAPI service: REST API for the React frontend, the agent and the assistant."""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agent, assistant, config as C, llm, planner
from .db import (Audit, Base, Event, Inventory, Proposal, SessionLocal, Transfer, audit, engine, get_db)
from .forecasting import clear_cache, get_forecast
from .guardrails import check_input
from .security import (ALL_PERMS, PERMS, check_scope, current_user, in_scope, make_token, require, verify_password)
from .seed import seed
from .services import (execute_proposal, invalidate_pending, receive_transfer, rows_with_forecast)
from .db import User


@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)
    if C.LLM_PRELOAD:
        llm.warm_up()      # background thread: the API is usable while the model loads
    yield


app = FastAPI(title="Retail Demand Forecast and Replenishment Planner", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=C.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
ROLE_SHORT = {"manager": "mgr", "staff": "staff", "finance": "fin"}


def prop_out(p: Proposal, user: User) -> dict:
    d = {"id": p.id, "run_id": p.run_id, "product": p.product, "type": p.type, "from_branch": p.from_branch,
         "to_branch": p.to_branch, "qty": p.qty, "status": p.status, "reason": p.reason,
         "created_at": p.created_at.isoformat()}
    if user.role == "staff":  # staff never see other branches' stock figures
        d["reason"] = (f"{p.to_branch} is short on {p.product}. This plan waits for manager approval."
                       if p.to_branch == user.branch else
                       f"{user.branch} has spare {p.product} that this plan would send to {p.to_branch}.")
    if "cost" in PERMS[user.role]:
        d.update(unit_cost=p.unit_cost, total_cost=p.total_cost, saved=p.saved)
    return d


def transfer_out(t: Transfer, user: User) -> dict:
    d = {"id": t.id, "code": t.code, "product": t.product, "type": t.type, "from_branch": t.from_branch,
         "to_branch": t.to_branch, "qty": t.qty, "status": t.status}
    if "cost" in PERMS[user.role]:
        d.update(cost=t.cost, saved=t.saved)
    return d


# ---------- auth ----------
class Login(BaseModel):
    username: str
    password: str


@app.post("/auth/login")
def login(body: Login, db=Depends(get_db)):
    u = db.query(User).filter_by(username=body.username.lower()).first()
    if not u or not verify_password(body.password, u.password_hash):
        audit(db, None, "login failed", body.username, False)
        raise HTTPException(401, "Wrong username or password")
    audit(db, u, "login")
    return {"access_token": make_token(u), "role": ROLE_SHORT[u.role], "role_name": u.role, "name": u.name,
            "branch": u.branch, "permissions": sorted(PERMS[u.role])}


@app.get("/me")
def me(user=Depends(current_user)):
    return {"username": user.username, "name": user.name, "role": user.role, "branch": user.branch,
            "permissions": sorted(PERMS[user.role])}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ai/status")
def ai_status(user=Depends(current_user)):
    """Which open-source models are in use and whether the LLM has finished loading."""
    from .rag import store
    return {"llm": llm.status(), "rag": {"backend": store().backend, "chunks": len(store().chunks)}}


# ---------- data ----------
@app.get("/snapshot")
def snapshot(user=Depends(require("dash")), db=Depends(get_db)):
    inv = []
    for r in rows_with_forecast(db):
        if not in_scope(user, r["branch"]):
            continue
        inv.append({**r, "need": planner.need(r["stock"], r["pending"], r["forecast"]),
                    "spare": planner.spare(r["stock"], r["forecast"])})
    events = [{"branch": e.branch, "product": e.product, "name": e.name, "uplift_pct": e.uplift_pct}
              for e in db.query(Event) if in_scope(user, e.branch)]
    last = db.query(Proposal).order_by(Proposal.run_id.desc()).first()
    props = []
    if last:
        q = db.query(Proposal).filter(Proposal.run_id == last.run_id, Proposal.status != "superseded")
        props = [prop_out(p, user) for p in q if in_scope(user, p.from_branch, p.to_branch)]
    ts = [transfer_out(t, user) for t in db.query(Transfer).order_by(Transfer.id.desc())
          if in_scope(user, t.from_branch, t.to_branch)]
    return {"inventory": inv, "events": events, "proposals": props, "transfers": ts}


@app.get("/forecast")
def forecast(product: str, branch: str, user=Depends(require("fc")), db=Depends(get_db)):
    if product not in C.PRODUCTS or branch not in C.BRANCHES:
        raise HTTPException(404, "Unknown product or branch")
    check_scope(db, user, branch)
    return get_forecast(db, branch, product)


class EventIn(BaseModel):
    branch: str
    product: str
    name: str = Field(min_length=2, max_length=120)
    uplift_pct: float = Field(gt=0, le=200)


@app.post("/events")
def add_event(body: EventIn, user=Depends(require("event")), db=Depends(get_db)):
    if body.product not in C.PRODUCTS or body.branch not in C.BRANCHES:
        raise HTTPException(404, "Unknown product or branch")
    check_scope(db, user, body.branch)
    db.add(Event(branch=body.branch, product=body.product, name=body.name, uplift_pct=body.uplift_pct, created_by=user.username))
    invalidate_pending(db)
    audit(db, user, "event logged", f"{body.name} (+{body.uplift_pct:.0f}%) {body.product} at {body.branch}")
    return {"ok": True}


class CountIn(BaseModel):
    branch: str
    product: str
    counted: int = Field(ge=0, le=1_000_000)
    reason: str = "Cycle count"


@app.post("/stock-counts")
def stock_count(body: CountIn, user=Depends(require("stock")), db=Depends(get_db)):
    check_scope(db, user, body.branch)
    inv = db.query(Inventory).filter_by(branch=body.branch, product=body.product).first()
    if not inv:
        raise HTTPException(404, "Unknown product or branch")
    old, inv.stock = inv.stock, body.counted
    invalidate_pending(db)
    audit(db, user, "stock count", f"{body.product} at {body.branch}: {old} to {body.counted} ({body.reason})")
    return {"ok": True}


# ---------- agent and human approval ----------
@app.post("/agent/run")
def run_agent(user=Depends(require("run")), db=Depends(get_db)):
    r = agent.run_agent(db, user)
    return {"run_id": r["run_id"], "engine": r["engine"], "trace": r["trace"],
            "proposals": [prop_out(p, user) for p in r["proposals"]]}


class Decision(BaseModel):
    approve: bool
    note: Optional[str] = None


@app.post("/proposals/{pid}/decision")
def decide(pid: int, body: Decision, user=Depends(require("approve")), db=Depends(get_db)):
    p = db.get(Proposal, pid)
    if not p:
        raise HTTPException(404, "Proposal not found")
    if p.status != "pending":
        raise HTTPException(409, f"Proposal is already {p.status}")
    t = None
    if body.approve:
        t = execute_proposal(db, p)
    p.status, p.decided_by, p.note = ("approved" if body.approve else "rejected"), user.username, body.note
    audit(db, user, f"proposal {p.status}", f"#{p.id} {p.type} {p.qty} {p.product} {p.from_branch} to {p.to_branch}")
    return {"proposal": prop_out(p, user), "transfer": transfer_out(t, user) if t else None}


@app.post("/transfers/{tid}/receive")
def receive(tid: int, user=Depends(require("recv")), db=Depends(get_db)):
    t = db.get(Transfer, tid)
    if not t:
        raise HTTPException(404, "Transfer not found")
    check_scope(db, user, t.to_branch)
    if t.status == "received":
        raise HTTPException(409, "Already received")
    receive_transfer(db, t)
    audit(db, user, "delivery received", f"{t.code}: {t.qty} {t.product} at {t.to_branch}")
    return transfer_out(t, user)


@app.get("/costs")
def costs(user=Depends(require("cost")), db=Depends(get_db)):
    ts = db.query(Transfer).all()
    pend = [p for p in db.query(Proposal).filter_by(status="pending")]
    return {"executed_spend": sum(t.cost for t in ts), "saved": sum(t.saved for t in ts),
            "pending_projected": sum(p.total_cost for p in pend),
            "transfer_share": (sum(t.type == "transfer" for t in ts) / len(ts)) if ts else 0,
            "actions": [transfer_out(t, user) for t in ts]}


@app.get("/audit")
def audit_log(limit: int = Query(200, le=1000), user=Depends(require("audit")), db=Depends(get_db)):
    rows = db.query(Audit).order_by(Audit.id.desc()).limit(limit).all()
    return [{"ts": a.ts.isoformat(), "username": a.username, "role": a.role, "action": a.action,
             "detail": a.detail, "allowed": a.allowed} for a in rows]


@app.get("/rbac/probe/{perm}")
def probe(perm: str, branch: Optional[str] = None, user=Depends(current_user), db=Depends(get_db)):
    """Lets the 'Try a blocked action' demo hit the real server-side checks."""
    if perm not in ALL_PERMS:
        raise HTTPException(404, "Unknown permission")
    if perm not in PERMS[user.role]:
        audit(db, user, f"blocked: {perm}", f"{user.role} attempted '{perm}'", False)
        raise HTTPException(403, f"{user.role} role cannot perform '{perm}'")
    if branch:
        check_scope(db, user, branch)
    audit(db, user, f"allowed: {perm}", branch or "")
    return {"allowed": True}


# ---------- assistant ----------
class Chat(BaseModel):
    message: str


@app.post("/assistant/chat")
def chat(body: Chat, user=Depends(require("chat")), db=Depends(get_db)):
    ok, reason = check_input(body.message)
    if not ok:
        audit(db, user, "blocked: prompt injection guard", body.message[:200], False)
        return {"answer": f"I can't act on that. {reason}", "tools": ["guardrail"], "sources": [], "blocked": True}
    return assistant.answer(db, user, body.message)


if C.STATIC_DIR.exists():  # serve the UI at /ui for one-command local runs
    app.mount("/ui", StaticFiles(directory=str(C.STATIC_DIR), html=True), name="ui")
