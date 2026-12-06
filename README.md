# StockSense — Retail Demand Forecast & Replenishment Planner

Multi-branch retail inventory intelligence platform powered by **ML Demand Forecasting**, **ChromaDB + MiniLM Vector RAG**, **LangGraph Agentic Orchestration**, and a **local Hugging Face LLM (`Qwen/Qwen2.5-0.5B-Instruct`)** — governed by server-side RBAC, branch isolation, numeric grounding guardrails, and a mandatory human-in-the-loop approval gate.

---

## Project Artifacts & Documentation Map

- **Version Changelogs & Roadmap (`versions/`):**
  - Full 8-phase evolution plan: [`versions/ROADMAP.md`](versions/ROADMAP.md)
  - Release notes per iteration: [`versions/version1.md`](versions/version1.md) (`v0.1`), [`versions/version2.md`](versions/version2.md) (`v0.2`), [`versions/version3.md`](versions/version3.md) (`v0.3`), [`versions/version4.md`](versions/version4.md) (`v0.4`), [`versions/version5.md`](versions/version5.md) (`v0.5`), [`versions/version6.md`](versions/version6.md) (`v0.6`), [`versions/version7.md`](versions/version7.md) (`v0.7`), ...
- **R&D Presentation (Root Folder):**
  - [`powerpoint_ppt(RND)/RETAIL DEMAND FORECAST AND REPLENISHMENT PLANNER.pdf`](powerpoint_ppt(RND)/RETAIL%20DEMAND%20FORECAST%20AND%20REPLENISHMENT%20PLANNER.pdf)
- **System Architecture & Deployment Plan:**
  - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Generated Multi-Table Retail Dataset:**
  - [`data/`](data/) (`branches.csv`, `suppliers.csv`, `products.csv`, `inventory_snapshot.csv`, `events.csv`, `sales_history.csv`)

---

## Application Workflow: Roles First, Then Features

### Step 1 — Role Selection Screen (Entry Point)
Opening StockSense presents the **Role Sign-In screen** first, previewing each role's branch scope and 10-point permission checklist before signing in via `POST /auth/login` (JWT):

| Role | Demo User (`demo123`) | Branch Scope | Permissions | Capabilities |
|---|---|---|---|---|
| **Operations Manager** | `karthika` | All branches (`Bengaluru`, `Chennai`, `Hyderabad`, `Delhi`) | `10 / 10` | Full access: run LangGraph agent, approve/reject proposals, log events & stock counts, receive deliveries, view costs & audit log |
| **Branch Staff** | `ravi` | **Delhi branch only** | `6 / 10` | View Delhi dashboard & forecasts, log Delhi events, update Delhi stock counts, receive inbound Delhi deliveries, ask AI assistant (no costs/audit) |
| **Finance** | `meera` | All branches (**read-only**) | `5 / 10` | View dashboard, forecasts, cost audit & transfer savings, audit log, and ask AI assistant (no writes or approvals) |

Users can switch roles anytime via **Switch role** in the sidebar to observe live navigation, scope isolation, and `403` RBAC enforcement.

---

### Step 2 — Core Features (In Operational Order)

1. **Role-Scoped Dashboard**
   - **Manager & Finance:** Network KPIs, Stock vs. Forecast charts, branch coverage bars, shortage/excess alerts, and LangGraph executive summary.
   - **Branch Staff:** Scoped Delhi-only stock table, KPIs, and inbound deliveries.
2. **ML Demand Forecasting & Event Uplift (`GET /forecast`, `POST /events`)**
   - Evaluates **Holt-Winters**, **Gradient Boosted Trees (`gbr-ml`)**, **Ridge (`ridge-ml`)**, and **Seasonal Naive** on a 14-day holdout backtest.
   - Auto-selects the lowest-WAPE model per SKU-branch, displays `MAE` / `RMSE` / `WAPE` and 90% prediction intervals, and applies local event uplifts.
3. **Physical Stock Entry (`POST /stock-counts`)**
   - Records cycle counts or write-offs (branch-scoped for Staff) and supersedes stale pending proposals.
4. **Agentic Replenishment Engine (`POST /agent/run`)**
   - 8-node **LangGraph** workflow (`collect_data` → `forecast_demand` → `analyze_risk` → `check_deliveries` → `optimize_replenishment` → `retrieve_policies` → `synthesize_reasoning` → `verify_grounding`).
   - Prioritizes inter-branch transfers (`Rs 45/unit` when `< 25%` of purchase cost) before supplier MOQ (`50`) purchase orders.
   - **Human-in-the-Loop Gate:** All proposals remain `pending` until an Operations Manager approves or rejects (`POST /proposals/{id}/decision`).
5. **Transfers, Orders & Delivery Receipt (`POST /transfers/{id}/receive`)**
   - Tracks approved transfers (`In transit` → `Received`); destination staff confirm physical receipt to update sellable stock.
6. **Cost Audit & RBAC Audit Log (`GET /costs`, `GET /audit`, `GET /rbac/probe/{perm}`)**
   - Tracks executed spend, transfer savings, and immutable server audit records including blocked `403` access attempts.
7. **LangGraph Tool-Calling AI Assistant (`POST /assistant/chat`)**
   - RBAC-filtered LangChain `StructuredTool`s (`get_stock`, `get_forecast`, `retrieve_policy`, `get_costs`, `get_proposals`, `simulate_what_if`) backed by ChromaDB RAG, multi-turn `ChatMessage` memory, prompt-injection defense, PII masking, and numeric fact-grounding.

---

### Step 3 — End-to-End Flow

```text
Role Sign-In -> Log Events / Stock Counts -> Run LangGraph ML+RAG Agent
-> Manager Approves / Rejects -> Staff Receives Delivery -> Finance & Audit Review
```

---

## 8-Phase Product Roadmap

Detailed updates for each phase live in [`versions/`](versions/) ([`versions/ROADMAP.md`](versions/ROADMAP.md)):

| Phase | Version | Focus | Status | Changelog |
|---|---|---|---|---|
| **1** | `v0.1` | Role-First Workflow, RBAC MVP, Planner & Docker Baseline | Completed | [`versions/version1.md`](versions/version1.md) |
| **2** | `v0.2` | 9,360-Row Dataset, ML Backtesting, ChromaDB RAG & LangGraph Core | Completed | [`versions/version2.md`](versions/version2.md) |
| **3** | `v0.3` | Native LLM-Driven ReAct Tool Calling & Reasoning Trace | Completed | [`versions/version3.md`](versions/version3.md) |
| **4** | `v0.4` | GenAI & ML Evaluation Suite (RAG + Forecast Benchmarks) | Completed | [`versions/version4.md`](versions/version4.md) |
| **5** | `v0.5` | Live CSV Dataset & Policy SOP Upload + Retraining | Completed | [`versions/version5.md`](versions/version5.md) |
| **6** | `v0.6` | Pure API-Driven Frontend & Interactive What-If Simulator | Completed | [`versions/version6.md`](versions/version6.md) |
| **7** | `v0.7` | Production Persistence, PostgreSQL + Docker & Security Hardening | Completed | [`versions/version7.md`](versions/version7.md) |
| **8** | `v0.8` | Final Release Polish, Benchmarks & Portfolio Packaging | Planned | `versions/version8.md` |

---

## Tech Stack (100% Local & Open Source)

| Tier | Implementation |
|---|---|
| **Frontend** | `frontend/index.html` + `frontend/api-mode.js` (served at `/ui/` or nginx `:8080`) |
| **Backend API** | FastAPI + SQLAlchemy + PyJWT (`backend/app/main.py`, `security.py`) |
| **ML Forecasting** | `statsmodels` Holt-Winters + `scikit-learn` (`GradientBoostingRegressor`, `Ridge`) |
| **Agent & Tools** | `langgraph` + `langchain-core` (`agent.py`, `assistant.py`) |
| **LLM & RAG** | `Qwen/Qwen2.5-0.5B-Instruct` (`transformers`) + `all-MiniLM-L6-v2` + `ChromaDB` |
| **Database** | SQLite (local) / PostgreSQL 16 (Docker) |

---

## Quick Start

### Run Locally (Without Docker)
```bash
cd backend
pip install -r requirements.txt -r requirements-llm.txt
python scripts/generate_dataset.py
uvicorn app.main:app --reload
```
- **Web UI:** http://127.0.0.1:8000/ui/
- **API Docs:** http://127.0.0.1:8000/docs

### Run With Docker
```bash
cp .env.example .env                 # set JWT_SECRET to a long random value
docker compose up --build
```
- **Web UI:** http://localhost:8080
- **API Docs:** http://localhost:8000/docs

### Run Tests
```bash
cd backend
pip install -r requirements.txt -r requirements-llm.txt -r requirements-dev.txt
pytest -v
```
