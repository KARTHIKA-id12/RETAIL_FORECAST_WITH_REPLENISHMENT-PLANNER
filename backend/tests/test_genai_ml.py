"""End-to-end verification of the real dataset, ML forecasting, ChromaDB RAG, LangGraph agent, and tool-calling assistant."""
import os

os.environ["DATABASE_URL"] = "sqlite:///./test_genai_ml.db"
os.environ["LLM_PRELOAD"] = "0"
if os.path.exists("test_genai_ml.db"):
    os.remove("test_genai_ml.db")

import pytest
from fastapi.testclient import TestClient

from app import agent, assistant, config as C, dataset, forecasting, rag
from app.db import AgentRun, Base, SessionLocal, User, engine
from app.main import app


@pytest.fixture(scope="module")
def client():
    forecasting.clear_cache()
    with TestClient(app) as c:
        yield c
    engine.dispose()
    if os.path.exists("test_genai_ml.db"):
        os.remove("test_genai_ml.db")


def login(c, username):
    r = c.post("/auth/login", json={"username": username, "password": "demo123"})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def test_dataset_generated_on_disk(tmp_path):
    info = dataset.generate_all(data_dir=tmp_path)
    assert info["ready"]
    assert info["branches"] == 4
    assert info["products"] == 6
    assert info["total_sales_rows"] == 9360
    assert set(info["files"].keys()) == set(dataset.REQUIRED_FILES)


def test_ml_forecasting_backtest_and_intervals(client):
    mgr = login(client, "karthika")
    r = client.get("/forecast?product=Headphones&branch=Delhi", headers=mgr)
    assert r.status_code == 200
    fc = r.json()
    assert fc["model"] in {"holt-winters", "gbr-ml", "ridge-ml", "seasonal-naive"}
    assert len(fc["forecast"]) == 7
    assert len(fc["lower_bound"]) == 7 and len(fc["upper_bound"]) == 7
    assert all(lo <= val <= hi for lo, val, hi in zip(fc["lower_bound"], fc["forecast"], fc["upper_bound"]))
    assert {"mae", "rmse", "wape"} <= set(fc["metrics"])
    assert len(fc["candidates"]) >= 2


def test_chromadb_vector_rag_is_active(client):
    mgr = login(client, "karthika")
    st = client.get("/ai/status", headers=mgr).json()
    assert st["orchestration"]["engine"] == "langgraph"
    assert st["rag"]["backend"].startswith("chromadb+")
    assert st["rag"]["chunks"] >= 10

    sr = client.get("/rag/search?q=transfer%20cost%20versus%20purchase&k=3", headers=mgr)
    assert sr.status_code == 200
    body = sr.json()
    assert body["backend"].startswith("chromadb+")
    assert len(body["results"]) == 3
    assert any("transfer" in d["text"].lower() for d in body["results"])


def test_langgraph_agent_run_and_history(client):
    mgr = login(client, "karthika")
    r = client.post("/agent/run", headers=mgr)
    assert r.status_code == 200
    data = r.json()
    assert data["engine"] == "langgraph"
    assert data["rag_backend"].startswith("chromadb+")
    assert data["executive_summary"]
    steps = [s["step"] for s in data["trace"]]
    assert "retrieve_policies" in steps and "verify_grounding" in steps

    runs = client.get("/agent/runs", headers=mgr).json()
    assert runs and runs[0]["run_id"] == data["run_id"]


def test_langgraph_assistant_multi_tool_and_memory(client):
    mgr = login(client, "karthika")
    r1 = client.post(
        "/assistant/chat",
        json={"message": "Check Delhi Headphones stock, forecast, and transfer policy", "session_id": "s1"},
        headers=mgr,
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["engine"] == "langgraph-react"
    assert not d1["blocked"]
    assert "get_stock" in d1["tools"] and "get_forecast" in d1["tools"] and "retrieve_policy" in d1["tools"]
    assert d1["sources"]
    assert len(d1["react_trace"]) == 3
    assert all({"hop", "mode", "thought", "action", "args", "observation"} <= set(s) for s in d1["react_trace"])

    # Follow-up question relying on conversation memory (mentions no branch, inherits Delhi)
    r2 = client.post(
        "/assistant/chat",
        json={"message": "What if demand rises 30% there?", "session_id": "s1"},
        headers=mgr,
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert "simulate_what_if" in d2["tools"]
    assert "Delhi" in d2["answer"]

    hist = client.get("/assistant/history?session_id=s1", headers=mgr).json()
    assert len(hist["messages"]) == 4
    assert len(hist["messages"][1]["react_trace"]) == 3


def test_native_llm_react_loop_and_rbac(client, monkeypatch):
    from app import llm

    monkeypatch.setattr(C, "LLM_PROVIDER", "transformers")
    monkeypatch.setattr(llm, "status", lambda: {"provider": "transformers", "model": "mock-qwen", "ready": True, "loading": False, "error": None})

    calls = iter([
        '{"thought": "Check Delhi Headphones stock first.", "action": "get_stock", "args": {"branch": "Delhi", "product": "Headphones"}}',
        '{"thought": "Check transfer policy rules.", "action": "retrieve_policy", "args": {"query": "transfer safety stock"}}',
        '{"thought": "Have enough observations.", "action": "final", "args": {}}',
    ])
    monkeypatch.setattr(llm, "plan_tools", lambda sys_p, usr_p, max_tokens=110: next(calls, '{"thought":"done","action":"final","args":{}}'))
    monkeypatch.setattr(llm, "synthesize", lambda q, f, **kw: (None, False))

    mgr = login(client, "karthika")
    res = client.post("/assistant/chat", json={"message": "Tell me about Delhi Headphones", "session_id": "s_llm"}, headers=mgr)
    assert res.status_code == 200
    body = res.json()
    assert body["engine"] == "langgraph-react"
    assert body["tools"] == ["get_stock", "retrieve_policy"]
    assert [s["mode"] for s in body["react_trace"]] == ["llm-react", "llm-react", "llm-react"]
    assert body["react_trace"][0]["action"] == "get_stock"
    assert body["react_trace"][1]["action"] == "retrieve_policy"
    assert body["react_trace"][2]["action"] == "final"

    # Even if LLM attempts a restricted tool for staff, act_step blocks it via RBAC
    monkeypatch.setattr(llm, "plan_tools", lambda sys_p, usr_p, max_tokens=110: '{"thought":"Check costs","action":"get_costs","args":{}}')
    staff = login(client, "ravi")
    blocked = client.post("/assistant/chat", json={"message": "Tell me branch summary", "session_id": "s_staff"}, headers=staff)
    assert blocked.status_code == 200
    assert blocked.json()["blocked"]
    assert "Access denied" in blocked.json()["answer"]


def test_dataset_endpoints(client):
    mgr = login(client, "karthika")
    s = client.get("/dataset/summary", headers=mgr)
    assert s.status_code == 200
    assert s.json()["ready"] and s.json()["total_sales_rows"] == 9360


def test_evals_suite_and_rbac(client):
    mgr, fin, staff = login(client, "karthika"), login(client, "meera"), login(client, "ravi")
    assert client.get("/evals/summary", headers=staff).status_code == 403
    assert client.get("/evals/summary", headers=fin).status_code == 200

    rep = client.get("/evals/summary", headers=mgr).json()
    rag = rep["rag"]
    assert rag["backend"].startswith("chromadb+")
    assert rag["hit_at_k"] >= 0.75
    assert rag["mrr"] >= 0.6

    fc = rep["forecasting"]
    assert fc["series_evaluated"] == 24
    assert fc["mean_wape"] < 20.0
    assert len(fc["scorecard"]) == 24

    gd = rep["guardrails"]
    assert gd["pass_rate"] == 1.0


def test_live_csv_policy_upload_and_retrain(client):
    mgr, staff = login(client, "karthika"), login(client, "ravi")

    # 1. Sales CSV upload (RBAC enforced + persists to DB without mutating repo data CSV via persist_csv=false)
    sales_csv = "date,branch,product,units\n2026-12-05,Delhi,Headphones,95\n"
    assert client.post(
        "/dataset/upload/sales?persist_csv=false",
        files={"file": ("extra_sales.csv", sales_csv.encode(), "text/csv")},
        headers=staff,
    ).status_code == 403
    up_s = client.post(
        "/dataset/upload/sales?persist_csv=false",
        files={"file": ("extra_sales.csv", sales_csv.encode(), "text/csv")},
        headers=mgr,
    )
    assert up_s.status_code == 200 and up_s.json()["rows_ingested"] == 1

    # Invalid CSV raises 400
    bad_csv = "date,branch,units\n2026-12-05,Delhi,10\n"
    assert client.post(
        "/dataset/upload/sales?persist_csv=false",
        files={"file": ("bad.csv", bad_csv.encode(), "text/csv")},
        headers=mgr,
    ).status_code == 400

    # 2. Policy upload -> immediate ChromaDB re-index -> semantic search -> cleanup delete
    custom_md = "# Warranty Returns Policy\n\n## Express Replacement\nDefective Smartwatches under 14 days receive express branch replacement.\n"
    up_p = client.post(
        "/policies/upload",
        files={"file": ("warranty_test_sop.md", custom_md.encode(), "text/markdown")},
        headers=mgr,
    )
    assert up_p.status_code == 200 and up_p.json()["filename"] == "warranty_test_sop.md"
    try:
        listed = client.get("/policies/list", headers=mgr).json()
        assert any(p["filename"] == "warranty_test_sop.md" for p in listed["policies"])
        hit = client.get("/rag/search?q=Defective%20Smartwatches%20express%20replacement&k=3", headers=mgr).json()
        assert any(d["source"] == "warranty_test_sop.md" for d in hit["results"])
    finally:
        dl = client.delete("/policies/warranty_test_sop.md", headers=mgr)
        assert dl.status_code == 200

    # 3. Retrain models & re-index RAG
    assert client.post("/models/retrain", headers=staff).status_code == 403
    rt = client.post("/models/retrain", headers=mgr)
    assert rt.status_code == 200
    assert rt.json()["forecasting"]["series_evaluated"] == 24
    assert rt.json()["rag"]["backend"].startswith("chromadb+")


def test_what_if_planner_simulator_and_rbac(client):
    mgr, staff, fin = login(client, "karthika"), login(client, "ravi"), login(client, "meera")

    # Manager simulates +50% uplift with tighter safety buffer and smaller MOQ
    sim = client.post(
        "/planner/simulate",
        json={"uplift_pct": 50.0, "safety_pct": 0.20, "moq": 25, "transfer_cost": 45.0},
        headers=mgr,
    )
    assert sim.status_code == 200
    body = sim.json()
    assert body["simulated"]["proposals_count"] >= body["baseline"]["proposals_count"]
    assert "total_cost" in body["simulated"] and "cost_diff" in body["delta"]

    # Finance can simulate read-only
    assert client.post("/planner/simulate", json={"uplift_pct": 20.0}, headers=fin).status_code == 200

    # Staff cannot simulate another branch and never receives cost fields
    assert client.post("/planner/simulate", json={"uplift_pct": 20.0, "branch": "Chennai"}, headers=staff).status_code == 403
    s_sim = client.post("/planner/simulate", json={"uplift_pct": 30.0}, headers=staff)
    assert s_sim.status_code == 200
    sb = s_sim.json()
    assert "total_cost" not in sb["simulated"]
    assert all("total_cost" not in p for p in sb["simulated"]["proposals"])


def test_frontend_pure_api_no_legacy_mocks():
    from pathlib import Path
    html = (Path(__file__).resolve().parents[2] / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (Path(__file__).resolve().parents[2] / "frontend" / "api-mode.js").read_text(encoding="utf-8")
    assert "function plan()" not in html and "const POL=" not in html
    assert "/planner/simulate" in js and "What-If Simulator" in js


def test_alembic_migration_creates_all_tables(tmp_path):
    import sqlite3
    from alembic import command
    from alembic.config import Config
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parents[1]
    db_file = tmp_path / "migrated.db"
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file}")

    old_url = C.DATABASE_URL
    C.DATABASE_URL = f"sqlite:///{db_file}"
    try:
        command.upgrade(cfg, "head")
    finally:
        C.DATABASE_URL = old_url

    with sqlite3.connect(db_file) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    expected = {
        "alembic_version", "users", "branches", "suppliers", "products", "sales",
        "inventory", "events", "proposals", "transfers", "agent_runs", "chat_messages", "audit_log",
    }
    assert expected <= tables


def test_security_hardening_headers_rate_limit_and_prod_check(client, monkeypatch):
    from app import security
    from pathlib import Path

    # Health check verifies DB & security headers
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["db"] == "connected" and h.json()["version"] == "0.8"
    assert h.headers.get("X-Content-Type-Options") == "nosniff"
    assert h.headers.get("X-Frame-Options") == "DENY"
    assert h.headers.get("X-Request-ID")

    # Production config rejects weak JWT_SECRET or wildcard CORS
    monkeypatch.setattr(C, "ENVIRONMENT", "production")
    monkeypatch.setattr(C, "JWT_SECRET", "dev-only-change-me-at-least-32-bytes-key")
    with pytest.raises(RuntimeError):
        security.validate_production_config()
    monkeypatch.setattr(C, "JWT_SECRET", "a-real-unique-production-jwt-secret-key-987654321")
    monkeypatch.setattr(C, "CORS_ORIGINS", ["*"])
    with pytest.raises(RuntimeError):
        security.validate_production_config()
    monkeypatch.setattr(C, "CORS_ORIGINS", ["https://stocksense.example.com"])
    security.validate_production_config()

    # Login rate limiter returns 429 after exceeding LOGIN_MAX_ATTEMPTS
    monkeypatch.setattr(C, "LOGIN_MAX_ATTEMPTS", 2)
    security.clear_login_rate_limit()
    try:
        assert client.post("/auth/login", json={"username": "ravi", "password": "wrong"}).status_code == 401
        assert client.post("/auth/login", json={"username": "ravi", "password": "wrong"}).status_code == 401
        assert client.post("/auth/login", json={"username": "ravi", "password": "wrong"}).status_code == 429
    finally:
        security.clear_login_rate_limit()

    # Upload size limit returns 413
    mgr = login(client, "karthika")
    monkeypatch.setattr(C, "MAX_UPLOAD_BYTES", 20)
    big = b"date,branch,product,units\n2026-12-05,Delhi,Headphones,95\n"
    assert client.post(
        "/dataset/upload/sales?persist_csv=false",
        files={"file": ("big.csv", big, "text/csv")},
        headers=mgr,
    ).status_code == 413

    # nginx proxies all Phase 2-6 endpoints and frontend contains no hardcoded password
    nginx_conf = (Path(__file__).resolve().parents[2] / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    for prefix in ("dataset", "rag", "evals", "policies", "models", "planner"):
        assert prefix in nginx_conf
    js = (Path(__file__).resolve().parents[2] / "frontend" / "api-mode.js").read_text(encoding="utf-8")
    assert "demo123" not in js and "loginPw" in js


def test_role_guide_and_permissions_exact_match():
    """Verify PM/NAVV/VP/guideFor match backend PERMS 1-to-1 with zero unauthorized or missing entries."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    from app import security

    js_path = Path(__file__).resolve().parents[2] / "frontend" / "api-mode.js"
    js = js_path.read_text(encoding="utf-8")

    # 1. Extra telemetry & separate guide ribbon must be removed; single ? Feature Guide remains
    assert "All Features Guide" not in js
    assert "Orchestration:" not in js
    assert "? Feature Guide" in js

    # 2. Verify PM matrix in api-mode.js equals backend PERMS
    pm_rows = re.findall(r"\['[^']+',\s*'([^']+)',\s*([01]),\s*([01]),\s*([01])\]", js)
    assert len(pm_rows) == 10
    fe_perms = {
        "manager": {perm for perm, m, _, _ in pm_rows if m == "1"},
        "staff": {perm for perm, _, s, _ in pm_rows if s == "1"},
        "finance": {perm for perm, _, _, f in pm_rows if f == "1"},
    }
    assert fe_perms == security.PERMS

    # 3. Verify NAVV & VP route permission mappings match
    navv = re.findall(r"\['([a-z]+)',\s*'([^']+)',\s*'([a-z]+)'\]", js.split("const NAVV = [", 1)[1].split("];", 1)[0])
    assert len(navv) == 13
    for k, _, perm in navv:
        assert f"{k}: '{perm}'" in js or f"  {k}: '{perm}'" in js

    # 4. Run actual api-mode.js in Node.js if available and check guide output for all 3 roles
    if shutil.which("node"):
        probe = r"""
const fs = require('fs');
const code = fs.readFileSync(process.argv[1], 'utf8');
const els = {
  main: { innerHTML: '' },
  nav: { innerHTML: '' },
  loginPw: { value: 'demo123', focus() {} },
};
const appEl = { style: {} };
const asideEl = { style: {} };
const roleEl = { innerHTML: '' };
global.document = {
  getElementById: (id) => els[id] || null,
  querySelector: (s) => s === '.app' ? appEl : s === 'aside' ? asideEl : s === '.role' ? roleEl : null,
  querySelectorAll: () => [],
  createElement: () => ({ className: '', textContent: '', remove() {} }),
  body: { appendChild() {} },
};
const payloads = {
  mgr: { access_token: 't1', role_name: 'manager', name: 'Karthika', branch: null },
  staff: { access_token: 't2', role_name: 'staff', name: 'Ravi', branch: 'Delhi' },
  fin: { access_token: 't3', role_name: 'finance', name: 'Meera', branch: null },
};
let curUser = 'mgr';
global.fetch = async (url) => {
  if (url.endsWith('/auth/login')) return { ok: true, json: async () => payloads[curUser] };
  if (url.endsWith('/snapshot')) return { ok: true, json: async () => ({ branches: ['Bengaluru','Chennai','Hyderabad','Delhi'], products: [{name:'Headphones',category:'Audio',unit_cost:500,mrp:999}], inventory: [{product:'Headphones',branch:'Delhi',stock:10,pending:0,forecast:20,need:12,spare:0}], events: [], proposals: [], transfers: [] }) };
  if (url.endsWith('/costs')) return { ok: true, json: async () => ({ executed_spend:0, saved:0, pending_projected:0, transfer_share:0, actions:[] }) };
  if (url.endsWith('/audit')) return { ok: true, json: async () => [] };
  if (url.endsWith('/assistant/history')) return { ok: true, json: async () => ({ messages: [] }) };
  if (url.endsWith('/ai/status')) return { ok: true, json: async () => ({ orchestration:{engine:'langgraph'}, rag:{backend:'chroma',chunks:19}, llm:{provider:'none'}, dataset:{total_sales_rows:9360} }) };
  if (url.endsWith('/dataset/summary')) return { ok: true, json: async () => ({ ready:true, total_sales_rows:9360, branches:4, products:6, suppliers:3, date_range:{start:'2025-01-01',end:'2026-01-01'}, files:{} }) };
  return { ok: true, json: async () => ({}) };
};
global.window = global;
global.API_URL = 'http://127.0.0.1:8000';
eval(code);
(async () => {
  const out = {};
  for (const r of ['mgr', 'staff', 'fin']) {
    curUser = r;
    await global.signin(r);
    const navKeys = [...els.nav.innerHTML.matchAll(/onclick="go\('([^']+)'\)"/g)].map(m => m[1]);
    const collapsed = els.main.innerHTML.split('<div class="top">')[0];
    global.toggleGuide();
    const expanded = els.main.innerHTML.split('<div class="top">')[0];
    const guideKeys = [...expanded.matchAll(/onclick="go\('([^']+)'\)"/g)].map(m => m[1]);
    const guideTitles = [...expanded.matchAll(/margin-bottom:4px"><b>([^<]+)<\/b>/g)].map(m => m[1]);
    out[r] = { navKeys, guideKeys, guideTitles, collapsedHasGrid: collapsed.includes('grid g3'), expanded, collapsed };
    global.signout();
  }
  console.log(JSON.stringify(out));
})();
"""
        proc = subprocess.run(["node", "-e", probe, str(js_path)], capture_output=True, text=True, check=True)
        import json
        res = json.loads(proc.stdout.strip().splitlines()[-1])

        assert res["mgr"]["navKeys"] == res["mgr"]["guideKeys"]
        assert len(res["mgr"]["guideTitles"]) == 13
        assert res["staff"]["navKeys"] == res["staff"]["guideKeys"]
        assert res["staff"]["guideTitles"] == [
            "Dashboard", "Forecast", "What-If Simulator", "Stock entry",
            "Branch plans", "Transfers and orders", "AI assistant", "Roles and access", "How it works"
        ]
        assert res["fin"]["navKeys"] == res["fin"]["guideKeys"]
        assert res["fin"]["guideTitles"] == [
            "Dashboard", "Forecast", "What-If Simulator", "Recommendations",
            "Transfers and orders", "Cost audit", "Evaluations", "AI assistant",
            "Roles and access", "How it works", "Audit log"
        ]
        for r in ("mgr", "staff", "fin"):
            assert "Orchestration:" not in res[r]["collapsed"]
            assert "All Features Guide" not in res[r]["collapsed"]
            assert not res[r]["collapsedHasGrid"]
            assert res[r]["collapsed"].count('class="card"') == 1
        # Ensure zero cost/admin/action leakage in staff guide and zero write-page leakage in finance guide
        staff_banner = res["staff"]["expanded"]
        assert "Cost audit" not in staff_banner and "Audit log" not in staff_banner
        assert "Data &amp; Policies" not in staff_banner and "Evaluations" not in staff_banner
        assert not re.search(r"\b(spend|approve|retrain|upload)\b", staff_banner, re.I)

        fin_banner = res["fin"]["expanded"]
        assert "Stock entry" not in fin_banner and "Data &amp; Policies" not in fin_banner
        assert not re.search(r"\b(save count|mark received|run the agent|retrain)\b", fin_banner, re.I)
