# StockSense — Retail Demand Forecast & Replenishment Planner

Multi-branch retail inventory intelligence platform powered by **ML Demand Forecasting with Holdout Backtesting**, **ChromaDB + MiniLM Vector RAG**, **LangGraph Agentic Orchestration**, and a **local Hugging Face LLM (`Qwen/Qwen2.5-0.5B-Instruct`)** — governed by server-side RBAC, branch isolation, numeric grounding guardrails, and a mandatory human-in-the-loop approval gate.

---

## Project Artifacts & Documentation Map

- **Version Changelogs & 8-Phase Roadmap (`versions/`):**
  - Complete roadmap (`v0.1` → `v0.8`): [`versions/ROADMAP.md`](versions/ROADMAP.md)
  - Release notes: [`version1.md`](versions/version1.md) · [`version2.md`](versions/version2.md) · [`version3.md`](versions/version3.md) · [`version4.md`](versions/version4.md) · [`version5.md`](versions/version5.md) · [`version6.md`](versions/version6.md) · [`version7.md`](versions/version7.md) · [`version8.md`](versions/version8.md)
- **R&D Presentation (Root Folder):**
  - [`powerpoint_ppt(RND)/RETAIL DEMAND FORECAST AND REPLENISHMENT PLANNER.pdf`](powerpoint_ppt(RND)/RETAIL%20DEMAND%20FORECAST%20AND%20REPLENISHMENT%20PLANNER.pdf)
- **Architecture & Model Card (`docs/`):**
  - System architecture & deployment: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
  - Model card & measured benchmarks: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
- **Generated Multi-Table Retail Dataset (`data/`):**
  - [`data/`](data/) (`branches.csv`, `suppliers.csv`, `products.csv`, `inventory_snapshot.csv`, `events.csv`, `sales_history.csv`)

---

## Application Workflow: Roles First, Then Features

### Step 1 — Role Selection Screen (Entry Point)
Opening StockSense presents the **Role Sign-In screen** first, with an account password field and 3 role cards previewing each role's branch scope and 10-point permission checklist before authenticating via `POST /auth/login` (PBKDF2 + JWT):

| Role | Username | Branch Scope | Permissions | Capabilities |
|---|---|---|---|---|
| **Operations Manager** | `karthika` | All branches (`Bengaluru`, `Chennai`, `Hyderabad`, `Delhi`) | `10 / 10` | Full access: run LangGraph agent, approve/reject proposals, upload CSVs/SOPs, retrain models, view evals, costs & audit log |
| **Branch Staff** | `ravi` | **Delhi branch only** | `6 / 10` | View Delhi dashboard & forecasts, run Delhi What-If simulator, log Delhi events/stock counts, receive inbound Delhi deliveries, ask AI assistant |
| **Finance** | `meera` | All branches (**read-only**) | `5 / 10` | View dashboard, forecasts, What-If simulator, evaluations, cost audit & transfer savings, audit log, and ask AI assistant |

Switch roles anytime via **Switch role** in the sidebar to observe live navigation, branch isolation, and `403` RBAC enforcement.

---

### Step 2 — Core Features (In Operational Order)

1. **Role-Scoped Dashboard**
   - Network KPIs, Stock vs. Forecast charts, branch coverage bars, shortage/excess alerts, and LangGraph executive summary (scoped to Delhi for Branch Staff).
2. **ML Demand Forecasting & Event Uplift (`GET /forecast`, `POST /events`)**
   - Backtests **Holt-Winters**, **Gradient Boosted Trees (`gbr-ml`)**, **Ridge (`ridge-ml`)**, and **Seasonal Naive** on a 14-day holdout (`Mean WAPE: 6.15%`, `Mean MAE: 1.26`).
   - Auto-selects the lowest-WAPE model per SKU-branch, returns 90% prediction intervals, and applies local event uplifts.
3. **Interactive What-If Simulator (`POST /planner/simulate`)**
   - Stress-test demand uplift `%`, safety buffer `%`, supplier MOQ, and transfer cost/unit without mutating live inventory.
4. **Physical Stock Entry (`POST /stock-counts`)**
   - Records cycle counts or write-offs (branch-scoped for Staff) and supersedes stale pending proposals.
5. **Agentic Replenishment Engine (`POST /agent/run`)**
   - 8-node **LangGraph** workflow (`collect_data` → `forecast_demand` → `analyze_risk` → `check_deliveries` → `optimize_replenishment` → `retrieve_policies` → `synthesize_reasoning` → `verify_grounding`).
   - Prioritizes inter-branch transfers (`Rs 45/unit` when `< 25%` of purchase cost) before supplier MOQ (`50`) purchase orders.
   - **Human-in-the-Loop Gate:** All proposals remain `pending` until an Operations Manager approves or rejects (`POST /proposals/{id}/decision`).
6. **Transfers, Orders & Delivery Receipt (`POST /transfers/{id}/receive`)**
   - Tracks approved transfers (`In transit` → `Received`); destination staff confirm physical receipt.
7. **GenAI & ML Evaluations (`GET /evals/summary`)**
   - Live benchmark suite reporting ChromaDB RAG retrieval (`Hit@3 = 1.0`, `MRR = 1.0`), 24-series forecast accuracy scorecard, and guardrail verification (`6/6`).
8. **Data & Policy MLOps (`POST /dataset/upload/*`, `POST /policies/upload`, `POST /models/retrain`)**
   - Upload new sales/inventory CSVs, publish or delete policy SOP `.md` documents with live ChromaDB re-indexing, and trigger model retraining.
9. **LangGraph ReAct AI Assistant (`POST /assistant/chat`)**
   - Iterative `reason_step` ⇄ `act_step` loop over RBAC-filtered LangChain `StructuredTool`s, ChromaDB RAG, persistent `ChatMessage` memory, and expandable UI reasoning traces.
10. **Cost Audit, RBAC Probe & Audit Log (`GET /costs`, `GET /audit`, `GET /rbac/probe/{perm}`)**
    - Immutable audit trail of logins, agent runs, decisions, and blocked `403` attempts.

---

### Step 3 — End-to-End Flow

```text
Role Sign-In -> Log Events / Stock Counts -> Run LangGraph ML+RAG Agent
-> Manager Approves / Rejects -> Staff Receives Delivery -> Evals & Audit Review
```

---

## 8-Phase Release History (All Phases Completed)

| Phase | Version | Focus | Status | Changelog |
|---|---|---|---|---|
| **1** | `v0.1` | Role-First Workflow, RBAC MVP, Planner & Docker Baseline | Completed | [`versions/version1.md`](versions/version1.md) |
| **2** | `v0.2` | 9,360-Row Dataset, ML Backtesting, ChromaDB RAG & LangGraph Core | Completed | [`versions/version2.md`](versions/version2.md) |
| **3** | `v0.3` | Native LLM-Driven ReAct Tool Calling & Reasoning Trace | Completed | [`versions/version3.md`](versions/version3.md) |
| **4** | `v0.4` | GenAI & ML Evaluation Suite (RAG + Forecast Benchmarks) | Completed | [`versions/version4.md`](versions/version4.md) |
| **5** | `v0.5` | Live CSV Dataset & Policy SOP Upload + Retraining | Completed | [`versions/version5.md`](versions/version5.md) |
| **6** | `v0.6` | Pure API-Driven Frontend & Interactive What-If Simulator | Completed | [`versions/version6.md`](versions/version6.md) |
| **7** | `v0.7` | Alembic Migrations, Docker/Nginx & Security Hardening | Completed | [`versions/version7.md`](versions/version7.md) |
| **8** | `v0.8` | Final Release Polish, E2E Verification & Model Card | Completed | [`versions/version8.md`](versions/version8.md) |

---

## Quick Start

### Run Locally (Without Docker)
```bash
cd backend
pip install -r requirements.txt -r requirements-llm.txt
python scripts/generate_dataset.py
alembic upgrade head
uvicorn app.main:app --reload
```
- **Web UI:** http://127.0.0.1:8000/ui/
- **API Docs:** http://127.0.0.1:8000/docs

### Run With Docker
```bash
cp .env.example .env                 # set a strong 32+ char JWT_SECRET
docker compose up --build
```
- **Web UI:** http://localhost:8080
- **API Docs:** http://localhost:8000/docs

### Run Tests & End-to-End Verification
```bash
cd backend
pip install -r requirements.txt -r requirements-llm.txt -r requirements-dev.txt
pytest -v
python scripts/verify_e2e.py
python scripts/run_evals.py
```
