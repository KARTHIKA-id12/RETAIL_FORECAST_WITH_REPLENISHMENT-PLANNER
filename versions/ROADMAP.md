# StockSense 8-Phase Product Roadmap (`v0.1` → `v0.8`)

This roadmap tracks the step-by-step evolution of StockSense from an MVP demo into a complete, production-ready GenAgentic AI & ML retail product. Detailed release notes for each completed phase are stored in `versions/version<N>.md`.

| Phase | Version | Milestone | Status | Key Deliverables |
|---|---|---|---|---|
| **Phase 1** | `v0.1` | Foundation, Role-First Workflow & RBAC MVP | Completed (`6164b78`) | Role-first login UI, JWT + RBAC + branch scope, deterministic planner, approval gate, audit log, Docker & CI baseline — [version1.md](version1.md) |
| **Phase 2** | `v0.2` | Dataset, ML Backtesting, Vector RAG & LangGraph Core | Completed (`f8b64fb`) | 9,360-row CSV dataset (`data/`), multi-model ML forecasting + 14d backtest, ChromaDB + MiniLM RAG (5 SOPs), 8-node LangGraph agent, multi-tool assistant with memory, live UI telemetry — [version2.md](version2.md) |
| **Phase 3** | `v0.3` | True LLM-Driven ReAct Tool Calling & Reasoning Trace | Completed (`1556ea9`) | Native LLM structured tool-calling & argument extraction in `assistant.py`, multi-hop `reason_step` ↔ `act_step` LangGraph loop, persistent ReAct thought/action/observation trace in UI — [version3.md](version3.md) |
| **Phase 4** | `v0.4` | GenAI & ML Evaluation Suite (RAG + Forecast Benchmarks) | Completed (`71d4d9a`) | Automated RAG retrieval eval (`Hit@3=1.0`, `MRR=1.0`), 24-series cross-SKU ML backtest scorecard (`Mean WAPE=6.15%`), guardrail suite, `GET /evals/summary` & UI tab — [version4.md](version4.md) |
| **Phase 5** | `v0.5` | Live CSV Data & Policy SOP Upload + Retraining | Completed (`f44fc4e`) | Upload sales/inventory CSVs and policy `.md` SOPs from UI/API, live ChromaDB re-indexing and 24-series forecast retraining — [version5.md](version5.md) |
| **Phase 6** | `v0.6` | Pure API-Driven Frontend & Interactive What-If Simulator | Completed (`7e750f2`) | Pure API-driven SPA (removed legacy mock fallback), non-mutating `POST /planner/simulate`, interactive What-If Simulator UI tab — [version6.md](version6.md) |
| **Phase 7** | `v0.7` | Production Persistence, PostgreSQL + Docker & Security Hardening | Completed (`45fc7a3`) | Alembic DB migrations (12 tables), structured JSON logging, removed client-side hardcoded password, rate limiting, upload limits, updated nginx & Docker — [version7.md](version7.md) |
| **Phase 8** | `v0.8` | Final Release Polish, Benchmarks & Portfolio Packaging | Completed (Current) | Automated E2E verification (`verify_e2e.py`), Model Card & Benchmark Report (`docs/MODEL_CARD.md`), refreshed `docs/ARCHITECTURE.md` & `README.md` — [version8.md](version8.md) |
