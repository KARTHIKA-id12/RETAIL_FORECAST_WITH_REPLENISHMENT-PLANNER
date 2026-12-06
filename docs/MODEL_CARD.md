# StockSense Model Card & Benchmark Report (`v0.8`)

## 1. System Overview
StockSense is a multi-branch retail demand forecasting and inventory replenishment system combining **time-series ML forecasting**, **vector RAG**, **LangGraph agentic workflows**, and a **local open-source LLM** (`Qwen/Qwen2.5-0.5B-Instruct`) with deterministic mathematical optimization and strict RBAC guardrails.

---

## 2. Forecasting Models (`backend/app/forecasting.py`)

### Candidate Models Evaluated per `(branch, product)`
Each of the 24 `(branch, product)` time series (390 days of daily sales in `data/sales_history.csv`) is backtested on a trailing **14-day holdout validation split** across four models:
1. **`holt-winters`**: `statsmodels` Exponential Smoothing (additive damped trend + 7-day seasonal cycle).
2. **`gbr-ml`**: `scikit-learn` `GradientBoostingRegressor` (`n_estimators=45`, `max_depth=3`) trained on engineered lags (`t-1`, `t-7`, `t-14`), 7-day & 28-day rolling means, 7-day rolling std, cyclical day-of-week (`sin`/`cos`), weekend flag, and trend index.
3. **`ridge-ml`**: `scikit-learn` `Ridge` regression (`alpha=2.0`) over the same engineered tabular features.
4. **`seasonal-naive`**: Weekday profile with recent/prior 14-day ratio scaling.

### Selection & Uncertainty
- **Selection metric:** Lowest holdout **WAPE** (tie-broken by **RMSE**), then refitted on full history for 7-day horizon prediction.
- **Prediction intervals:** 90% confidence band (`±1.645 × RMSE`) scaled by local event uplift.

### Measured 24-Series Benchmark (`backend/scripts/run_evals.py`)
| Metric | Measured Result |
|---|---|
| Series evaluated | `24` (`4 branches × 6 products`) |
| Mean WAPE (14-day holdout) | `6.15%` |
| Mean MAE | `1.26` units/day |
| Mean RMSE | `1.68` units/day |
| Model Win Distribution | `gbr-ml`: `12` · `holt-winters`: `9` · `ridge-ml`: `3` |
| Best / Worst Series WAPE | `3.75%` (Chennai Powerbank) / `7.92%` (Delhi Earbuds) |

---

## 3. Vector RAG (`backend/app/rag.py`)
- **Corpus:** 5 retail SOP & governance markdown documents in `backend/app/policies/` (`19` chunks via `RecursiveCharacterTextSplitter`, `chunk_size=450`, `chunk_overlap=60`).
- **Embeddings & Store:** `sentence-transformers/all-MiniLM-L6-v2` + persistent `ChromaDB` (`hnsw:space=cosine`).
- **Measured Retrieval Quality (8-query benchmark):**
  - `Hit@3`: **`1.0` (`100%`)**
  - `MRR`: **`1.0`**
  - `Keyword Recall`: **`0.938`**
  - `Mean Top Cosine Score`: **`0.671`**

---

## 4. Generative LLM & Grounding Guardrails (`backend/app/llm.py`, `backend/app/guardrails.py`)
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` via Hugging Face `transformers` (configurable via `LLM_MODEL`, e.g., `Qwen/Qwen2.5-1.5B-Instruct`; runs locally on CPU with zero external API keys).
- **Guardrails (`6/6` checks passing):**
  1. **Deterministic quantity authority:** All replenishment quantities are computed by `planner.py`, never by the LLM.
  2. **Numeric grounding verification (`numbers_grounded`):** Rejects any LLM output introducing numbers absent from retrieved facts and retries once with a strict prompt before falling back deterministically.
  3. **Prompt-injection defense:** Input screening (`check_input`) and retrieved-document sanitization (`sanitize_doc`).
  4. **PII masking:** Automatic redaction of email and phone patterns (`mask_pii`).
  5. **Human-in-the-loop approval:** Proposals remain `pending` until Operations Manager approval (`POST /proposals/{id}/decision`).
  6. **Server-side RBAC & Branch Isolation:** JWT (`iss="stocksense"`), permission dependencies, branch scoping, login rate limiting (`429`), upload size caps (`413`), and audit logging.

---

## 5. Limitations & Intended Use
- Intended as a decision-support tool for retail inventory planners with mandatory human approval before stock movement.
- Default `0.5B` CPU model prioritizes low memory footprint; for higher phrasing nuance in multi-turn ReAct tool calling, configure `LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct`.
