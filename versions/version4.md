# Version 0.4 — GenAI & ML Evaluation Suite (RAG + Forecast Benchmarks)

**Phase:** Phase 4 of 8

## Summary of Improvements over v0.3
Adds an automated **GenAI & ML Evaluation Suite** measuring ChromaDB vector RAG retrieval accuracy, 24-series cross-SKU demand forecasting backtest accuracy, and numeric grounding / security guardrails, exposed via CLI, REST API, and a dedicated **Evaluations** UI tab.

## New & Upgraded Features
- **Evaluation Engine (`backend/app/evals.py`, `backend/scripts/run_evals.py`)**
  - **RAG Retrieval Benchmark (`evaluate_rag`):** Runs 8 curated policy & governance queries against `chromadb+all-MiniLM-L6-v2` (19 chunks), scoring `Hit@3 = 1.0`, `MRR = 1.0`, `Keyword Recall = 0.938`, and `Mean Top Score = 0.671`.
  - **Cross-SKU ML Backtest Scorecard (`evaluate_forecasting`):** Evaluates all 24 `branch × product` series on the 14-day holdout split: `Mean WAPE = 6.15%`, `Mean MAE = 1.26`, `Mean RMSE = 1.68` (`gbr-ml`: 12 wins, `holt-winters`: 9 wins, `ridge-ml`: 3 wins).
  - **Guardrail & Grounding Benchmark (`evaluate_guardrails`):** Verifies 6/6 checks (`100%`) across numeric hallucination rejection, prompt-injection blocking, document sanitization, and PII masking.
- **RBAC-Protected API (`backend/app/main.py`)**
  - Added `GET /evals/summary` (Manager & Finance only; `403` for Branch Staff), recording `"evals run"` in the audit log.
- **Evaluations UI Tab (`frontend/index.html`, `frontend/api-mode.js`)**
  - Added **Evaluations** sidebar view with KPI cards, model win distribution tags, RAG retrieval table, and 24-row cross-SKU backtest scorecard.
- **Verification (`backend/tests/test_genai_ml.py`)**
  - Added `test_evals_suite_and_rbac` (`28 passed` total).
