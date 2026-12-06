"""FastAPI service: REST API for the StockSense UI, LangGraph replenishment agent, ML forecasting, and RAG assistant."""
from contextlib import asynccontextmanager
import datetime as dt
import json
import logging
import time
from typing import Optional
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import text

from . import agent, assistant, config as C, dataset, evals, llm, planner, rag
from .db import (AgentRun, Audit, Base, Branch, Event, Inventory, Product, Proposal,
                 Sale, SessionLocal, Supplier, Transfer, User, audit, engine, get_db)
from .forecasting import clear_cache, get_forecast, warm_up as warm_forecasts
from .guardrails import check_input
from .logging_cfg import configure_logging
from .rag import store
from .security import (ALL_PERMS, PERMS, check_login_rate_limit, check_scope, clear_login_rate_limit,
                       current_user, in_scope, make_token, record_failed_login, require,
                       validate_production_config, verify_password)
from .seed import load_from_dataset, seed
from .services import (cost_map, execute_proposal, invalidate_pending, receive_transfer, rows_with_forecast)

log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app):
    configure_logging()
    validate_production_config()
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)
    store()                # build/verify ChromaDB vector index on startup before spawning background threads
    if C.LLM_PRELOAD:
        warm_forecasts(SessionLocal)  # prewarm ML forecast cache so first /snapshot & login are instant
        llm.warm_up()      # background thread: API stays responsive while model loads
    yield


app = FastAPI(title="StockSense: Retail Demand Forecast & Replenishment Planner", version="0.8", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=C.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
ROLE_SHORT = {"manager": "mgr", "staff": "staff", "finance": "fin"}


@app.middleware("http")
async def security_and_logging_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    t0 = time.monotonic()
    response = await call_next(request)
    dur_ms = round((time.monotonic() - t0) * 1000, 1)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if request.url.path.startswith("/ui"):
        response.headers["Cache-Control"] = "no-store"
    log.info(
        f"{request.method} {request.url.path} -> {response.status_code}",
        extra={
            "request_id": req_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": dur_ms,
            "client_ip": request.client.host if request.client else "-",
        },
    )
    return response


async def _read_bounded_upload(file: UploadFile) -> str:
    data = await file.read()
    if len(data) > C.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File exceeds maximum allowed size ({C.MAX_UPLOAD_BYTES} bytes)")
    return data.decode("utf-8", errors="replace")


def prop_out(p: Proposal, user: User) -> dict:
    d = {
        "id": p.id, "run_id": p.run_id, "product": p.product, "type": p.type,
        "from_branch": p.from_branch, "to_branch": p.to_branch, "qty": p.qty,
        "status": p.status, "reason": p.reason, "created_at": p.created_at.isoformat(),
    }
    if user.role == "staff":  # staff never see other branches' stock figures or costs
        d["reason"] = (
            f"{p.to_branch} is short on {p.product}. This plan waits for manager approval."
            if p.to_branch == user.branch else
            f"{user.branch} has spare {p.product} that this plan would send to {p.to_branch}."
        )
    if "cost" in PERMS[user.role]:
        d.update(unit_cost=p.unit_cost, total_cost=p.total_cost, saved=p.saved)
    return d


def transfer_out(t: Transfer, user: User) -> dict:
    d = {
        "id": t.id, "code": t.code, "product": t.product, "type": t.type,
        "from_branch": t.from_branch, "to_branch": t.to_branch, "qty": t.qty, "status": t.status,
    }
    if "cost" in PERMS[user.role]:
        d.update(cost=t.cost, saved=t.saved)
    return d


# ---------- auth ----------
class Login(BaseModel):
    username: str
    password: str


@app.post("/auth/login")
def login(body: Login, request: Request, db=Depends(get_db)):
    rate_key = f"{request.client.host if request.client else 'local'}:{body.username.lower()}"
    check_login_rate_limit(rate_key)
    u = db.query(User).filter_by(username=body.username.lower()).first()
    if not u or not verify_password(body.password, u.password_hash):
        record_failed_login(rate_key)
        audit(db, None, "login failed", body.username, False)
        raise HTTPException(401, "Wrong username or password")
    clear_login_rate_limit(rate_key)
    audit(db, u, "login")
    return {
        "access_token": make_token(u), "role": ROLE_SHORT[u.role], "role_name": u.role,
        "name": u.name, "branch": u.branch, "permissions": sorted(PERMS[u.role]),
    }


@app.get("/me")
def me(user=Depends(current_user)):
    return {"username": user.username, "name": user.name, "role": user.role, "branch": user.branch,
            "permissions": sorted(PERMS[user.role])}


@app.get("/health")
def health(db=Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "version": "0.8", "db": "connected", "environment": C.ENVIRONMENT}
    except Exception:
        return JSONResponse({"status": "degraded", "version": "0.8", "db": "error"}, status_code=503)


@app.get("/ai/status")
def ai_status(user=Depends(current_user)):
    """Active open-source GenAI, RAG, and LangGraph runtime status."""
    st = store()
    try:
        import langgraph  # noqa: F401
        lg_ready = True
    except ImportError:
        lg_ready = False
    return {
        "llm": llm.status(),
        "rag": {
            "backend": st.backend,
            "embed_model": C.EMBED_MODEL,
            "chunks": len(st.chunks),
            "error": st.error,
        },
        "orchestration": {"engine": "langgraph" if lg_ready else "sequential", "langgraph_installed": lg_ready},
        "dataset": dataset.summary(),
    }


# ---------- dataset ----------
@app.get("/dataset/summary")
def dataset_summary_endpoint(user=Depends(require("dash")), db=Depends(get_db)):
    info = dataset.summary()
    info["branches_list"] = [b.name for b in db.query(Branch).order_by(Branch.name)]
    info["suppliers"] = [
        {"id": s.id, "name": s.name, "lead_time_days": s.lead_time_days,
         "festival_lead_time_days": s.festival_lead_time_days, "reliability_pct": s.reliability_pct}
        for s in db.query(Supplier)
    ]
    return info


@app.post("/dataset/reload")
def dataset_reload(regenerate: bool = Query(False), user=Depends(require("run")), db=Depends(get_db)):
    if regenerate:
        dataset.generate_all()
    load_from_dataset(db, reset_operational=True)
    invalidate_pending(db)
    clear_cache()
    audit(db, user, "dataset reloaded", f"regenerate={regenerate}")
    return {"ok": True, "summary": dataset.summary()}


@app.post("/dataset/upload/sales")
async def upload_sales_csv(
    file: UploadFile = File(...),
    mode: str = Query("append", pattern="^(append|replace)$"),
    persist_csv: bool = Query(True),
    user=Depends(require("run")),
    db=Depends(get_db),
):
    raw = await _read_bounded_upload(file)
    valid_branches = {b.name for b in db.query(Branch)} or set(C.BRANCHES)
    valid_products = {p.name: p.mrp for p in db.query(Product)}
    try:
        parsed = dataset.parse_sales_csv(raw, valid_branches, set(valid_products.keys()) or set(C.PRODUCTS), valid_products)
    except ValueError as e:
        raise HTTPException(400, str(e))

    if mode == "replace":
        db.query(Sale).delete()
    objs = [
        Sale(
            date=dt.date.fromisoformat(r["date"]),
            branch=r["branch"],
            product=r["product"],
            units=r["units"],
            unit_price=r["unit_price"],
            promo_flag=bool(r["promo_flag"]),
            holiday_flag=bool(r["holiday_flag"]),
            stockout_flag=bool(r["stockout_flag"]),
        )
        for r in parsed
    ]
    db.bulk_save_objects(objs)
    db.commit()

    if persist_csv:
        sales_path = C.DATA_DIR / "sales_history.csv"
        existing = [] if mode == "replace" or not sales_path.exists() else dataset.read_csv(sales_path)
        fields = ["date", "branch", "product", "units", "unit_price", "promo_flag", "holiday_flag", "stockout_flag", "revenue"]
        dataset._write_csv(sales_path, fields, existing + parsed)

    invalidate_pending(db)
    clear_cache()
    audit(db, user, "sales csv uploaded", f"{file.filename}: {len(parsed)} rows ({mode})")
    return {"ok": True, "rows_ingested": len(parsed), "mode": mode, "total_db_sales": db.query(Sale).count()}


@app.post("/dataset/upload/inventory")
async def upload_inventory_csv(
    file: UploadFile = File(...),
    persist_csv: bool = Query(True),
    user=Depends(require("run")),
    db=Depends(get_db),
):
    raw = await _read_bounded_upload(file)
    valid_branches = {b.name for b in db.query(Branch)} or set(C.BRANCHES)
    valid_products = {p.name for p in db.query(Product)} or set(C.PRODUCTS)
    try:
        parsed = dataset.parse_inventory_csv(raw, valid_branches, valid_products)
    except ValueError as e:
        raise HTTPException(400, str(e))

    for r in parsed:
        inv = db.query(Inventory).filter_by(branch=r["branch"], product=r["product"]).first()
        if inv:
            inv.stock, inv.pending = r["stock"], r["pending"]
        else:
            db.add(Inventory(**r))
    db.commit()

    if persist_csv:
        inv_rows = [
            {"branch": i.branch, "product": i.product, "stock": i.stock, "pending": i.pending}
            for i in db.query(Inventory).order_by(Inventory.product, Inventory.branch)
        ]
        dataset._write_csv(C.DATA_DIR / "inventory_snapshot.csv", ["branch", "product", "stock", "pending"], inv_rows)

    invalidate_pending(db)
    audit(db, user, "inventory csv uploaded", f"{file.filename}: {len(parsed)} rows")
    return {"ok": True, "rows_updated": len(parsed)}


@app.get("/policies/list")
def policies_list(user=Depends(require("chat"))):
    st = store()
    return {"backend": st.backend, "total_chunks": len(st.chunks), "policies": rag.list_policies()}


@app.post("/policies/upload")
async def policies_upload(file: UploadFile = File(...), user=Depends(require("run")), db=Depends(get_db)):
    content = await _read_bounded_upload(file)
    try:
        res = rag.save_policy(file.filename or "custom_policy.md", content)
    except ValueError as e:
        raise HTTPException(400, str(e))
    audit(db, user, "policy uploaded", f"{res['filename']} -> {res['total_chunks']} chunks ({res['backend']})")
    return {"ok": True, **res}


@app.delete("/policies/{filename}")
def policies_delete(filename: str, user=Depends(require("run")), db=Depends(get_db)):
    try:
        res = rag.delete_policy(filename)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError:
        raise HTTPException(404, "Policy file not found")
    audit(db, user, "policy deleted", f"{filename} -> {res['total_chunks']} chunks")
    return {"ok": True, **res}


@app.post("/models/retrain")
def retrain_models(user=Depends(require("run")), db=Depends(get_db)):
    clear_cache()
    fc_rep = evals.evaluate_forecasting(db)
    st = store(refresh=True)
    audit(db, user, "models retrained", f"mean_wape={fc_rep['mean_wape']}%, rag_chunks={len(st.chunks)}")
    return {
        "ok": True,
        "forecasting": {k: v for k, v in fc_rep.items() if k != "scorecard"},
        "rag": {"backend": st.backend, "chunks": len(st.chunks)},
    }


# ---------- data ----------
@app.get("/snapshot")
def snapshot(user=Depends(require("dash")), db=Depends(get_db)):
    inv = []
    for r in rows_with_forecast(db):
        if not in_scope(user, r["branch"]):
            continue
        inv.append({
            **r,
            "need": planner.need(r["stock"], r["pending"], r["forecast"]),
            "spare": planner.spare(r["stock"], r["forecast"]),
        })
    events = [
        {"branch": e.branch, "product": e.product, "name": e.name, "uplift_pct": e.uplift_pct}
        for e in db.query(Event) if in_scope(user, e.branch)
    ]
    last = db.query(Proposal).order_by(Proposal.run_id.desc()).first()
    props = []
    if last:
        q = db.query(Proposal).filter(Proposal.run_id == last.run_id, Proposal.status != "superseded")
        props = [prop_out(p, user) for p in q if in_scope(user, p.from_branch, p.to_branch)]
    ts = [
        transfer_out(t, user) for t in db.query(Transfer).order_by(Transfer.id.desc())
        if in_scope(user, t.from_branch, t.to_branch)
    ]
    products = [
        {"name": p.name, "category": p.category, "unit_cost": p.unit_cost if "cost" in PERMS[user.role] else None,
         "mrp": p.mrp, "moq": p.moq, "lead_time_days": p.lead_time_days}
        for p in db.query(Product).order_by(Product.name)
    ]
    last_run = db.query(AgentRun).order_by(AgentRun.run_id.desc()).first()
    run_meta = None
    if last_run:
        run_meta = {
            "run_id": last_run.run_id,
            "engine": last_run.engine,
            "llm_model": last_run.llm_model,
            "rag_backend": last_run.rag_backend,
            "executive_summary": last_run.executive_summary if "cost" in PERMS[user.role] else None,
            "trace": json.loads(last_run.trace_json or "[]"),
        }
    return {
        "inventory": inv,
        "events": events,
        "proposals": props,
        "transfers": ts,
        "products": products,
        "branches": [b.name for b in db.query(Branch).order_by(Branch.name)] or C.BRANCHES,
        "last_run": run_meta,
    }


@app.get("/forecast")
def forecast(product: str, branch: str, user=Depends(require("fc")), db=Depends(get_db)):
    valid_products = {p.name for p in db.query(Product)} or set(C.PRODUCTS)
    valid_branches = {b.name for b in db.query(Branch)} or set(C.BRANCHES)
    if product not in valid_products or branch not in valid_branches:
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
    valid_products = {p.name for p in db.query(Product)} or set(C.PRODUCTS)
    valid_branches = {b.name for b in db.query(Branch)} or set(C.BRANCHES)
    if body.product not in valid_products or body.branch not in valid_branches:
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
    return {
        "run_id": r["run_id"],
        "engine": r["engine"],
        "rag_backend": r["rag_backend"],
        "executive_summary": r["executive_summary"],
        "trace": r["trace"],
        "proposals": [prop_out(p, user) for p in r["proposals"]],
    }


@app.get("/agent/runs")
def list_agent_runs(limit: int = Query(10, le=50), user=Depends(require("dash")), db=Depends(get_db)):
    rows = db.query(AgentRun).order_by(AgentRun.run_id.desc()).limit(limit).all()
    return [
        {
            "run_id": r.run_id,
            "engine": r.engine,
            "llm_model": r.llm_model,
            "rag_backend": r.rag_backend,
            "proposals_count": r.proposals_count,
            "transfers_count": r.transfers_count,
            "purchases_count": r.purchases_count,
            "total_cost": r.total_cost if "cost" in PERMS[user.role] else None,
            "total_saved": r.total_saved if "cost" in PERMS[user.role] else None,
            "executive_summary": r.executive_summary if "cost" in PERMS[user.role] else None,
            "created_by": r.created_by,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


class SimulateIn(BaseModel):
    uplift_pct: float = Field(default=25.0, ge=-50.0, le=200.0)
    branch: Optional[str] = None
    product: Optional[str] = None
    safety_pct: float = Field(default=C.SAFETY_PCT, ge=0.0, le=0.50)
    moq: int = Field(default=C.MOQ, ge=1, le=500)
    transfer_cost: float = Field(default=C.TRANSFER_COST_PER_UNIT, ge=0.0, le=1000.0)


@app.post("/planner/simulate")
def simulate_planner(body: SimulateIn, user=Depends(require("fc")), db=Depends(get_db)):
    """Non-mutating multi-branch What-If replenishment simulation."""
    if body.branch:
        valid_branches = {b.name for b in db.query(Branch)} or set(C.BRANCHES)
        if body.branch not in valid_branches:
            raise HTTPException(404, "Unknown branch")
        check_scope(db, user, body.branch)
    if body.product:
        valid_products = {p.name for p in db.query(Product)} or set(C.PRODUCTS)
        if body.product not in valid_products:
            raise HTTPException(404, "Unknown product")

    target_branch = user.branch if user.role == "staff" else body.branch
    base_rows = rows_with_forecast(db)
    sim_rows = []
    for r in base_rows:
        apply_b = (target_branch is None) or (r["branch"] == target_branch)
        apply_p = (body.product is None) or (r["product"] == body.product)
        scale = (1.0 + body.uplift_pct / 100.0) if (apply_b and apply_p) else 1.0
        sim_rows.append({**r, "forecast": max(0, int(round(r["forecast"] * scale)))})

    costs_by_sku = cost_map(db)
    base_all = planner.build_plan(base_rows, costs_by_sku)
    sim_all = planner.build_plan(
        sim_rows,
        costs_by_sku,
        safety_pct=body.safety_pct,
        moq=body.moq,
        transfer_cost=body.transfer_cost,
    )

    def _filter_props(props):
        out = []
        for p in props:
            if not in_scope(user, p["from_branch"], p["to_branch"]):
                continue
            item = dict(p)
            if "cost" not in PERMS[user.role]:
                item.pop("unit_cost", None)
                item.pop("total_cost", None)
                item.pop("saved", None)
                item["reason"] = (
                    f"{p['to_branch']} would be short on {p['product']}."
                    if p["to_branch"] == user.branch else
                    f"{user.branch} would have spare {p['product']} to send to {p['to_branch']}."
                )
            out.append(item)
        return out

    base_vis = _filter_props(base_all)
    sim_vis = _filter_props(sim_all)
    show_cost = "cost" in PERMS[user.role]

    def _stats(props):
        d = {
            "proposals_count": len(props),
            "transfers_count": sum(1 for p in props if p["type"] == "transfer"),
            "purchases_count": sum(1 for p in props if p["type"] == "purchase"),
        }
        if show_cost:
            d["total_cost"] = round(sum(p["total_cost"] for p in props), 2)
            d["total_saved"] = round(sum(p["saved"] for p in props), 2)
        return d

    b_stats, s_stats = _stats(base_vis), _stats(sim_vis)
    delta = {"proposals_diff": s_stats["proposals_count"] - b_stats["proposals_count"]}
    if show_cost:
        delta["cost_diff"] = round(s_stats["total_cost"] - b_stats["total_cost"], 2)
        delta["saved_diff"] = round(s_stats["total_saved"] - b_stats["total_saved"], 2)

    audit(db, user, "what-if simulated", f"uplift={body.uplift_pct:+.0f}% safety={body.safety_pct*100:.0f}% moq={body.moq}")
    return {"baseline": b_stats, "simulated": {**s_stats, "proposals": sim_vis}, "delta": delta}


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
    return {
        "executed_spend": sum(t.cost for t in ts),
        "saved": sum(t.saved for t in ts),
        "pending_projected": sum(p.total_cost for p in pend),
        "transfer_share": (sum(t.type == "transfer" for t in ts) / len(ts)) if ts else 0,
        "actions": [transfer_out(t, user) for t in ts],
    }


@app.get("/audit")
def audit_log(limit: int = Query(200, le=1000), user=Depends(require("audit")), db=Depends(get_db)):
    rows = db.query(Audit).order_by(Audit.id.desc()).limit(limit).all()
    return [
        {"ts": a.ts.isoformat(), "username": a.username, "role": a.role, "action": a.action,
         "detail": a.detail, "allowed": a.allowed}
        for a in rows
    ]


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


# ---------- RAG & assistant ----------
@app.get("/rag/search")
def rag_search(q: str = Query(min_length=2, max_length=200), k: int = Query(3, ge=1, le=8), user=Depends(require("chat"))):
    st = store()
    return {"backend": st.backend, "query": q, "results": st.search(q, k)}


@app.get("/evals/summary")
def evals_summary(k: int = Query(3, ge=1, le=5), user=Depends(require("cost")), db=Depends(get_db)):
    report = evals.run_all(db, k=k)
    audit(
        db,
        user,
        "evals run",
        f"RAG Hit@{k}={report['rag']['hit_at_k']} MRR={report['rag']['mrr']} MeanWAPE={report['forecasting']['mean_wape']}%",
    )
    return report


class Chat(BaseModel):
    message: str
    session_id: str = Field(default="default", max_length=80)


@app.post("/assistant/chat")
def chat(body: Chat, user=Depends(require("chat")), db=Depends(get_db)):
    ok, reason = check_input(body.message)
    if not ok:
        audit(db, user, "blocked: prompt injection guard", body.message[:200], False)
        return {"answer": f"I can't act on that. {reason}", "tools": ["guardrail"], "sources": [], "blocked": True}
    return assistant.answer(db, user, body.message, session_id=body.session_id)


@app.get("/assistant/history")
def chat_history(session_id: str = "default", user=Depends(require("chat")), db=Depends(get_db)):
    return {"session_id": session_id, "messages": assistant.history_for_user(db, user, session_id=session_id)}


if C.STATIC_DIR.exists():  # serve the UI at /ui for one-command local runs
    app.mount("/ui", StaticFiles(directory=str(C.STATIC_DIR), html=True), name="ui")
