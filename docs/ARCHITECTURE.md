# Architecture, Workflow, and Deployment Plan (`v0.8`)

## 1. Problem & Role-First User Model
Multi-branch retail networks experience simultaneous stockouts and overstocks due to weekday seasonality, promotions, and local demand events. StockSense forecasts 7-day demand per `(branch, product)`, accounts for inbound pending deliveries, prioritizes cost-saving inter-branch transfers over new vendor purchases, retrieves SOP rationale via vector RAG, and enforces a mandatory human-in-the-loop approval gate.

| Role | Demo User | Scope | Capabilities |
|---|---|---|---|
| **Operations Manager** | `karthika` | All 4 branches | Full access: run LangGraph agent, approve/reject proposals, upload CSVs/SOPs, retrain models, view costs & audit logs |
| **Branch Staff** | `ravi` | **Delhi only** | View Delhi dashboard & forecasts, log Delhi events/stock counts, receive deliveries, run Delhi What-If, ask AI assistant (no costs/audit) |
| **Finance** | `meera` | All branches (**read-only**) | View dashboard, forecasts, What-If simulator, evaluations, cost savings, audit log, and ask AI assistant |

---

## 2. System Architecture

```mermaid
flowchart TB
  subgraph UI["Pure API Frontend (index.html + api-mode.js / nginx :8080)"]
    ROLE["Role-First JWT Sign-In"] --> VIEWS["Dashboard · Forecast · What-If · Stock · Recommendations · Evals · DataOps · Assistant · Audit"]
  end
  VIEWS -- "REST/JSON + Bearer JWT + X-Request-ID" --> API
  subgraph API["FastAPI Backend (:8000) + Security Middleware"]
    SEC["RBAC · Branch Scope · Rate Limit · Upload Cap · Guardrails"]
    ENDPOINTS["REST Endpoints + Structured JSON Logging"]
  end
  API -- "SQLAlchemy + Alembic (12 tables)" --> DB[("PostgreSQL 16 (Docker) / SQLite (Local)")]
  API --> ML["ML Forecasting Engine (Holt-Winters · GBR · Ridge · Seasonal Naive)"]
  API --> LG["LangGraph Replenishment & ReAct Agents"]
  LG --> RAG["ChromaDB + all-MiniLM-L6-v2 Vector RAG (5 SOPs)"]
  LG --> LLM["Local Transformers LLM (Qwen2.5-0.5B-Instruct) + Numeric Grounding"]
```

---

## 3. LangGraph Workflows

### A. 8-Node Replenishment Agent (`backend/app/agent.py`)
```mermaid
flowchart LR
  A[collect_data] --> B[forecast_demand] --> C[analyze_risk] --> D[check_deliveries] --> E[optimize_replenishment]
  E -- "proposals exist" --> F[retrieve_policies] --> G[synthesize_reasoning] --> H[verify_grounding]
  H -- "ungrounded & retry < 1" --> G
  H -- "verified" --> S[Save pending + AgentRun]
  E -- "all covered" --> Z[END]
```

### B. Cyclic ReAct AI Assistant (`backend/app/assistant.py`)
```mermaid
flowchart LR
  IN[guardrail_in] -- "safe" --> R[reason_step]
  IN -- "injection" --> OUT[guardrail_out]
  R -- "tool call" --> ACT[act_step] --> R
  R -- "final / max 3 hops" --> SYN[synthesize] --> OUT
```

---

## 4. Database Schema & Migrations
Managed with **Alembic** (`backend/alembic/`) across 12 tables:
`users`, `branches`, `suppliers`, `products`, `sales`, `inventory`, `events`, `proposals`, `transfers`, `agent_runs`, `chat_messages`, `audit_log`.

---

## 5. Security & Production Hardening
- **Zero hardcoded frontend secrets:** Account passwords entered on the Role Sign-In screen (`#loginPw`), hashed server-side with PBKDF2-HMAC-SHA256.
- **JWT + RBAC:** `iss="stocksense"` + `iat` + `exp` claims, server-side permission checks (`403` audited), and branch isolation.
- **Abuse protections:** Sliding-window login rate limiting (`429`), upload size caps (`413`), HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), and `validate_production_config()` fail-fast checks.
- **AI Safety:** Prompt-injection input/doc screening, PII masking, and strict `numbers_grounded` verification.

---

## 6. Deployment & Verification
- **Docker Compose:** `cp .env.example .env && docker compose up --build` (runs PostgreSQL 16, `alembic upgrade head` + FastAPI/Transformers backend, and nginx reverse proxy on `:8080`).
- **Tests:** `cd backend && pytest -v` (33 tests covering API, RBAC, dataset, ML backtest, ChromaDB RAG, LangGraph agent & ReAct loop, evals, uploads, What-If simulator, Alembic migrations, and security hardening).
- **E2E Verification:** `cd backend && python scripts/verify_e2e.py`.
