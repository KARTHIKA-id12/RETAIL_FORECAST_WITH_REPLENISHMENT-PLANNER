# Version 0.8 — Final Release Polish, Benchmarks & Portfolio Packaging

**Phase:** Phase 8 of 8 (Final Product Release)

## Summary of Improvements over v0.7
Completes the 8-phase transformation into a verified, portfolio-ready **GenAgentic AI & ML** product with an automated end-to-end verification script, a comprehensive Model Card & Benchmark Report, and refreshed architecture documentation.

## New & Upgraded Features
- **Automated End-to-End Verification (`backend/scripts/verify_e2e.py`)**
  - Exercises the full product lifecycle against an isolated database: `/health`, RBAC & branch-scope denials, Staff event & stock counts, LangGraph replenishment agent, Manager approval + Staff delivery receipt, What-If simulation, LangGraph ReAct assistant + injection guardrails, and the RAG/ML evaluation suite.
- **Model Card & Benchmarks (`docs/MODEL_CARD.md`)**
  - Documents the 4-model ML forecasting pipeline (`Holt-Winters`, `gbr-ml`, `ridge-ml`, `seasonal-naive`), measured 24-series holdout accuracy (`Mean WAPE = 6.15%`, `Mean MAE = 1.26`), ChromaDB + MiniLM RAG benchmarks (`Hit@3 = 1.0`, `MRR = 1.0`), LLM numeric grounding safety nets (`6/6`), and system limitations.
- **Architecture & Release Documentation (`docs/ARCHITECTURE.md`, `README.md`, `versions/ROADMAP.md`)**
  - Updated system diagrams, LangGraph topologies, 12-table Alembic schema notes, and security architecture to reflect the final `v0.8` product.
  - Bumped FastAPI & `/health` version to `"0.8"`.
