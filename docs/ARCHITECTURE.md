# Architecture, workflow and deployment plan

## Problem and users
A retailer runs several branches. Seasonal demand and local events make manual stock planning unreliable, so one branch
holds excess stock while another runs short (example: Headphones, Bengaluru 500 on hand vs 200 forecast; Delhi 50 on hand vs
397 forecast). StockSense forecasts demand, checks pending deliveries, compares an inter-branch transfer with a new purchase,
explains the choice, and waits for a manager.

| Role | Who | Can do |
|---|---|---|
| Operations Manager | Karthika | Everything: run the agent, approve or reject, costs, audit log |
| Branch Staff | Ravi (Delhi) | Log events, stock counts, receive deliveries, ask the assistant. Own branch only, no costs |
| Finance | Meera | Read-only: dashboard, forecasts, costs and savings, audit log |

## Features to build (MVP, all implemented)
1. Demand forecasting (Holt-Winters weekly seasonality + local-event uplift)
2. Inventory monitoring: shortages and surplus per branch and product
3. Delivery tracking: pending deliveries are counted before any purchase is suggested
4. Transfer optimisation: surplus above the 10% safety buffer moves first, if transfer cost < 25% of purchase cost
5. Purchase recommendations: remaining gap rounded up to the supplier MOQ
6. AI insights: RAG over policy documents + a local open-source LLM that phrases the reason
7. Manager approval: nothing changes stock until `POST /proposals/{id}/decision` by a manager

## Architecture
```mermaid
flowchart TB
  subgraph UI[Frontend - nginx :8080]
    M[Manager: approve plans] --- S[Branch staff: log events and stock] --- F[Finance: cost audit]
  end
  UI -- REST/JSON + JWT --> API
  subgraph API[Backend - FastAPI :8000]
    RBAC[Business rules + RBAC + guardrails]
    TOOLS[Agent tool endpoints]
  end
  API -- SQL/ORM --> DB[(PostgreSQL / SQLite<br/>inventory, sales, events,<br/>deliveries, proposals, audit)]
  API <-- tool calls --> AGENT
  subgraph AGENT[Agentic AI engine - same container]
    LG[LangGraph workflow] --> FC[Forecasting: pandas + statsmodels]
    LG --> PL[Planner: transfer vs purchase rules]
    LG --> LLM[Hugging Face Transformers LLM<br/>Qwen2.5-Instruct, local CPU]
    LG --> RAG[RAG: ChromaDB + MiniLM embeddings]
  end
```

## Agent workflow (LangGraph)
```mermaid
flowchart LR
  A[collect_data] --> B[forecast_demand] --> C[compare_stock] --> D[identify_imbalance] --> E[check_deliveries] --> G{decide}
  G -- surplus exists --> T[Transfer] --> X[explain]
  G -- no surplus --> P[Purchase] --> X
  G -- stock sufficient --> N[No action]
  X --> H[Save as pending] --> M{Manager}
  M -- approve --> U[Update inventory + audit] 
  M -- reject --> R[Log rejection]
```
Quantities come only from `planner.py`. The LLM never sets a number: its text is discarded if it contains any number
that is not in the facts it was given.

## Stack (all open source, no cloud services)
Python + FastAPI, LangChain core + LangGraph, Hugging Face Transformers (`Qwen/Qwen2.5-0.5B-Instruct` by default),
sentence-transformers (`all-MiniLM-L6-v2`) + ChromaDB for RAG, pandas + statsmodels, SQLAlchemy, PostgreSQL, nginx, Docker.

## Security guardrails
RBAC and branch scope on every endpoint (403 + audit entry) · JWT auth · assistant tools are an allow-list per role ·
prompt-injection screening on user input and on retrieved documents · PII masking · LLM output grounded on facts ·
human approval before any stock change · audit log of agent runs, decisions and blocked attempts.

## Deployment plan (Docker)
1. `cp .env.example .env` and set a long random `JWT_SECRET`.
2. `docker compose up --build` builds the backend image. The build downloads the LLM and embedding weights **once** and
   bakes them into the image, so the running container needs no internet.
3. Services: `db` (PostgreSQL 16), `backend` (FastAPI, waits for db, health-checked), `frontend` (nginx, proxies API calls).
4. Open http://localhost:8080. The database is created and seeded on first start.
5. Swap models without code changes: `LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct docker compose up --build`.
   For a GPU host, install the CUDA build of torch in the Dockerfile and add a GPU reservation to the compose service.
6. Production hardening: HTTPS in front of nginx, real secrets, Alembic migrations instead of `create_all`, restricted CORS.

## Testing
`cd backend && pip install -r requirements.txt -r requirements-llm.txt -r requirements-dev.txt && pytest -q`
covers RBAC, branch scope, the agent, approval flow, guardrails, planner rules and the LLM layer.

## AI tool usage (for the submission)
This project was built with Claude (Anthropic) assisting with code generation. The runtime assistant uses an open-source model
(Qwen2.5-Instruct) through Hugging Face Transformers. All generated code is explained here and covered by tests.
