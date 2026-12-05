# Version 0.2 — Real Dataset, ML Backtesting, Vector RAG & LangGraph Core

**Phase:** Phase 2 of 8

## Summary of Improvements over v0.1
Transforms StockSense from an in-memory, fallback-heavy demo into a working local **GenAI + ML** system backed by a persisted 9,360-row retail dataset, multi-model ML backtesting, ChromaDB + MiniLM vector RAG, conditional LangGraph workflows, and a local `Qwen2.5-0.5B-Instruct` LLM.

## New & Upgraded Features
- **Multi-Table Retail Dataset & Pipeline (`backend/app/dataset.py`, `backend/scripts/generate_dataset.py`, `data/`)**
  - Generates 6 reproducible CSV datasets under `data/`: `branches.csv` (4), `suppliers.csv` (2), `products.csv` (6), `inventory_snapshot.csv` (24), `events.csv` (2), and `sales_history.csv` (**9,360 daily records** spanning 390 days with trend, seasonality, promotions, holidays, and stockout flags).
  - `seed.py` ingests directly from `data/*.csv`; added `GET /dataset/summary` and `POST /dataset/reload`.
- **ML Forecasting & 14-Day Holdout Backtesting (`backend/app/forecasting.py`)**
  - Evaluates **Holt-Winters Exponential Smoothing** (`statsmodels`), **Gradient Boosted Trees (`gbr-ml`)** & **Ridge Regression (`ridge-ml`)** with engineered lag/rolling/cyclical features (`scikit-learn`), and **Seasonal Naive** on a 14-day validation holdout.
  - Selects lowest-WAPE model per SKU-branch, computes `MAE`, `RMSE`, `WAPE`, candidate leaderboard, and 90% prediction intervals (`lower_bound`–`upper_bound`).
- **Production Vector RAG Knowledge Base (`backend/app/rag.py`, `backend/app/policies/`)**
  - Expanded policies to 5 SOP documents (`inventory_policy.md`, `replenishment_guidelines.md`, `supplier_info.md`, `transfer_economics.md`, `rbac_governance.md`).
  - Chunked with `RecursiveCharacterTextSplitter`, embedded with `sentence-transformers/all-MiniLM-L6-v2`, persisted in `ChromaDB` (19 chunks, cosine similarity scores), and exposed via `GET /rag/search`.
- **Conditional LangGraph Replenishment Agent (`backend/app/agent.py`, `backend/app/llm.py`)**
  - Upgraded to an 8-node `StateGraph` (`collect_data` → `forecast_demand` → `analyze_risk` → `check_deliveries` → `optimize_replenishment` → `retrieve_policies` → `synthesize_reasoning` → `verify_grounding` with conditional retry).
  - Pre-cached local `Qwen/Qwen2.5-0.5B-Instruct` with strict `numbers_grounded` validation and persisted `AgentRun` executive summaries (`GET /agent/runs`).
- **LangGraph Multi-Tool AI Assistant with Memory (`backend/app/assistant.py`)**
  - Replaced regex-only routing with a 5-node `StateGraph` calling RBAC-filtered LangChain `StructuredTool`s (`get_stock`, `get_forecast`, `retrieve_policy`, `get_costs`, `get_proposals`, `simulate_what_if`).
  - Persists multi-turn conversation history in `ChatMessage` (`GET /assistant/history`).
- **UI & Test Suite Upgrades (`frontend/`, `backend/tests/test_genai_ml.py`)**
  - Live AI/ML telemetry banner, 14-day model backtest leaderboard, 90% CI display, LangGraph executive summary, multi-turn chat, and live ChromaDB RAG & dataset explorer.
  - Added 6 new end-to-end GenAI/ML tests (`26 passed` total).
