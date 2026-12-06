# Version 0.5 — Live CSV Dataset & Policy SOP Upload + Retraining

**Phase:** Phase 5 of 8

## Summary of Improvements over v0.4
Adds live MLOps & LLMOps capabilities so Operations Managers can upload new sales or inventory CSV files, publish or delete policy SOP markdown documents with automatic ChromaDB re-embedding, and trigger full 24-series ML forecast retraining from the API or UI without restarting the server.

## New & Upgraded Features
- **CSV Validation & Ingestion (`backend/app/dataset.py`, `backend/app/main.py`)**
  - `parse_sales_csv` & `parse_inventory_csv` validate schema, ISO dates, branches, SKUs, and non-negative units.
  - `POST /dataset/upload/sales` (`append` or `replace` mode) and `POST /dataset/upload/inventory` update SQLite/PostgreSQL and `data/*.csv`, invalidate stale pending proposals, and clear forecast caches (Manager only; `403` for Staff/Finance).
- **Dynamic Policy Management & ChromaDB Re-indexing (`backend/app/rag.py`, `backend/app/main.py`)**
  - `GET /policies/list` reports all policy `.md` files, byte sizes, and indexed chunk counts.
  - `POST /policies/upload` sanitizes uploaded `.md` policies against prompt injection, validates safe filenames, saves to `policies/`, and immediately re-embeds into `ChromaDB` (`chromadb+all-MiniLM-L6-v2`).
  - `DELETE /policies/{filename}` removes custom uploaded SOPs while protecting the 5 core policies.
- **Live Model Retraining Endpoint (`POST /models/retrain`)**
  - Clears forecast cache, re-runs 14-day holdout model selection across all 24 `branch × product` series, and refreshes the ChromaDB vector index.
- **Data & Policies UI Tab (`frontend/index.html`, `frontend/api-mode.js`)**
  - Added Manager-only **Data & Policies** view with Sales/Inventory CSV uploaders, direct Markdown SOP editor/uploader, policy table, and one-click **Retrain Models & Re-index RAG**.
- **Verification (`backend/tests/test_genai_ml.py`)**
  - Added `test_live_csv_policy_upload_and_retrain` (`29 passed` total).
