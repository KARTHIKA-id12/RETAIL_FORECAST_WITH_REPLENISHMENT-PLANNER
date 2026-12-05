# StockSense — Retail Demand Forecast and Replenishment Planner (v0.1)

Multi-branch retail inventory planner powered by demand forecasting, deterministic replenishment optimization, policy-grounded RAG, and a local open-source LLM — protected by server-side RBAC, branch scoping, and a mandatory human-in-the-loop approval gate.

---

## Version 0.1 Workflow: Roles First, Then Features

### 1. Role Selection Screen (Entry Point)
When you open StockSense, the **Role Sign-In screen** appears first (`Choose a role to sign in. Each role sees different pages, data and actions`). Each role card previews the user's name, branch scope, and exact `✓` / `✗` permission checklist across 10 capabilities before signing in via `POST /auth/login` (JWT):

| Role | Demo User (`demo123`) | Branch Scope | Permissions | Primary Responsibilities |
|---|---|---|---|---|
| **Operations Manager** | `karthika` | All branches (Bengaluru, Chennai, Hyderabad, Delhi) | `10 / 10` | Full access: run the replenishment agent, approve/reject proposals, log events & stock counts, receive deliveries, view costs & audit log |
| **Branch Staff** | `ravi` | **Delhi branch only** | `6 / 10` | View Delhi dashboard & forecasts, log Delhi local events, update Delhi stock counts, receive inbound Delhi deliveries, view Delhi-scoped plans (without costs), ask the AI assistant |
| **Finance** | `meera` | All branches (**read-only**) | `5 / 10` | View dashboard, forecasts, cost audit & transfer savings, audit log, and ask the AI assistant (cannot modify stock, log events, run agent, or approve plans) |

You can switch roles at any time from the sidebar (**Switch role**) to see the navigation menu, data scope, and allowed actions adapt immediately.

---

### 2. Version 0.1 Features (In Workflow Order)

1. **Role-Scoped Dashboard**
   - **Manager & Finance:** Network KPIs (units in stock, 7-day forecast demand, product-branch shortages, suggested actions), Stock vs. Forecast bar chart by product, branch coverage bars, shortage/excess alerts, and quick agent launch.
   - **Branch Staff (Delhi):** Scoped KPIs (`Units on shelf`, `Forecast demand, 7 days`, `Products running short`), Delhi stock position table, and inbound deliveries heading to Delhi.
2. **Demand Forecasting & Local Event Uplift**
   - 7-day demand forecast (`pandas` + `statsmodels` Holt-Winters with seasonal weekday-profile fallback) plotted alongside 14 days of history and last year's same week (`GET /forecast`).
   - **Log a local event** (`POST /events`, e.g., festival sale or marathon weekend with `%` uplift). Available to Manager (any branch) and Staff (own branch only); read-only for Finance.
3. **Physical Stock Entry**
   - Record cycle counts, damaged/lost adjustments, or deliveries (`POST /stock-counts`). Scoped to the user's branch for Staff. Saving a count automatically invalidates stale pending proposals so the next agent run uses fresh stock.
4. **Agentic Replenishment Recommendations (`POST /agent/run`)**
   - Orchestrated with **LangGraph** (with sequential fallback) and a live 7-step **Agent Trace**:
     1. `collect_data` — load sales, stock, and pending deliveries
     2. `forecast_demand` — compute 7-day demand per product and branch
     3. `compare_stock` — compare on-hand stock against forecast + 10% safety buffer
     4. `identify_imbalance` — detect branches with surplus above safety target
     5. `check_deliveries` — subtract pending inbound deliveries from shortages
     6. `decide` — prioritize inter-branch transfers first (if transfer cost < 25% of purchase cost), then vendor purchase orders rounded to supplier MOQ (50 units), or no action
     7. `explain` — attach policy citations via RAG and natural-language reasoning
   - **Human-in-the-Loop Approval Gate:** All proposals are saved as `pending`. Nothing moves stock until the **Operations Manager** clicks **Approve** or **Reject** (`POST /proposals/{id}/decision`). Staff see `Branch plans` filtered to their branch without cost data.
5. **Transfers, Orders & Delivery Receipt**
   - Tracks approved transfers and vendor purchase orders (`In transit` → `Received`).
   - Manager and destination Branch Staff confirm receipt (**Mark received**, `POST /transfers/{id}/receive`) to move units from inbound pending into on-hand stock.
6. **Cost Audit** *(Manager & Finance)*
   - Displays executed spend, total savings from inter-branch transfers vs. new purchases, pending projected spend, transfer share `%`, executed action ledger, and unit economics (`GET /costs`).
7. **AI Inventory Assistant**
   - Role-scoped conversational Q&A (`POST /assistant/chat`) backed by an allow-list of server tools (`assistant.TOOLS`), RAG over policy markdown files (`backend/app/policies/*.md`), prompt-injection screening, PII masking, and numeric fact-grounding.
8. **Roles and Access Probe**
   - Live permission matrix highlighting the active role, plus **Try a blocked action** buttons (`GET /rbac/probe/{perm}`) that hit real server-side RBAC checks and log `403` denials to the audit trail.
9. **How It Works & Audit Log**
   - Built-in visual workflow diagram, 4-tier architecture overview, and server-side **Audit Log** (`GET /audit`, Manager & Finance) recording logins, stock counts, events, agent runs, approvals/rejections, deliveries, and blocked access attempts.

---

### 3. End-to-End Operational Flow

1. **Sign in** as a role (`karthika`, `ravi`, or `meera`).
2. **Update inputs:** Branch Staff or Manager logs local events or physical stock counts.
3. **Run agent:** Operations Manager triggers the replenishment agent and reviews the 7-step trace and policy-backed explanations.
4. **Approve / Reject:** Operations Manager approves or rejects each `pending` proposal.
5. **Execute & Receive:** Approved plans create transfers/orders; destination Branch Staff marks deliveries as received.
6. **Audit:** Finance and Operations Manager review spend, savings, and the immutable audit log.

---

## Open-Source AI & Tech Stack (Runs 100% Locally)

| Layer | Technology / Model | Notes |
|---|---|---|
| **Frontend** | HTML / CSS / Vanilla JS (`frontend/index.html`, `api-mode.js`) | Served by nginx (`:8080`) or FastAPI `/ui` (`:8000/ui/`) |
| **Backend API** | FastAPI (`backend/app/main.py`) | JWT auth, server-side RBAC & branch scoping (`security.py`) |
| **Forecasting** | `pandas` + `statsmodels` Holt-Winters | Plus local-event uplift; weekday-profile fallback if `statsmodels` is absent |
| **Orchestration** | LangGraph (`backend/app/agent.py`) | 7-node replenishment flow with human approval gate |
| **LLM** | `Qwen/Qwen2.5-0.5B-Instruct` via Hugging Face `transformers` | Configurable via `LLM_MODEL`; set `LLM_PROVIDER=none` for rules-only mode. Numbers are strictly fact-grounded against `planner.py` |
| **RAG** | `sentence-transformers/all-MiniLM-L6-v2` + ChromaDB (`backend/app/rag.py`) | Indexes `backend/app/policies/*.md` with keyword fallback |
| **Database** | PostgreSQL 16 (Docker) / SQLite (local) | Tables: `users`, `inventory`, `sales`, `events`, `proposals`, `transfers`, `audit_log` |

More architecture diagrams and deployment details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Quick Start

### Option A: Run with Docker (recommended)
```bash
cp .env.example .env          # set JWT_SECRET to a long random value
docker compose up --build     # first build downloads open-source models (~1 GB) once
```
- **Web UI:** http://localhost:8080
- **API Docs:** http://localhost:8000/docs

### Option B: Run Locally Without Docker
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
```
- **Web UI:** http://localhost:8000/ui/
- **API Docs:** http://localhost:8000/docs

To enable the local Hugging Face LLM locally:
```bash
pip install -r requirements-llm.txt
LLM_PROVIDER=transformers uvicorn app.main:app
```

---

## Running Tests
```bash
cd backend
pip install -r requirements.txt -r requirements-llm.txt -r requirements-dev.txt
pytest -q
```
Covers authentication, RBAC and branch scoping, agent transfer-vs-purchase logic, human approval gate, delivery receipt, guardrails, and LLM numeric grounding.

---

## Key API Endpoints
`POST /auth/login` · `GET /me` · `GET /health` · `GET /ai/status` · `GET /snapshot` · `GET /forecast` · `POST /events` · `POST /stock-counts` · `POST /agent/run` · `POST /proposals/{id}/decision` · `POST /transfers/{id}/receive` · `GET /costs` · `GET /audit` · `GET /rbac/probe/{perm}` · `POST /assistant/chat`
