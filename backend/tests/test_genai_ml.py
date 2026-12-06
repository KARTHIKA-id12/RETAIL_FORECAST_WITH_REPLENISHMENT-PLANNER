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
