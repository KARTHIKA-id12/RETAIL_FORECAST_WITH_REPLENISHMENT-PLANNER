# Version 0.6 — Pure API-Driven Frontend & Interactive What-If Simulator

**Phase:** Phase 6 of 8

## Summary of Improvements over v0.5
Eliminates all legacy client-side mock simulation logic from `frontend/index.html`, refactoring the UI into a 100% pure API-driven SPA backed by FastAPI, and adds a non-mutating **Interactive Multi-Branch What-If Simulator** across both backend and frontend.

## New & Upgraded Features
- **Parameterized Planner & Simulation Endpoint (`backend/app/planner.py`, `backend/app/main.py`)**
  - Added configurable `safety_pct`, `moq`, and `transfer_cost` parameters to `planner.target()`, `need()`, `spare()`, and `build_plan()`.
  - Added non-mutating `POST /planner/simulate` endpoint comparing **Baseline** vs **Simulated** proposals, transfer/purchase counts, spend, and savings deltas, while enforcing branch isolation (`403` on out-of-scope branches) and hiding cost figures from Branch Staff.
- **Pure API-Driven Frontend (`frontend/index.html`, `frontend/api-mode.js`)**
  - Removed all hardcoded mock inventory dictionaries (`D`), client-side `plan()`, fake `answer()`, and synthetic `series()` from `frontend/index.html`.
  - Consolidated state management, XSS-safe escaping (`esc()`), live telemetry, and all 13 role-gated views into a clean API controller (`frontend/api-mode.js`).
- **Interactive What-If Simulator UI Tab (`frontend/api-mode.js`)**
  - Added **What-If Simulator** sidebar view with controls for Demand Uplift % (`-30%` to `+150%`), Branch scope, Product filter, Safety Buffer %, Supplier MOQ, and Transfer Cost/Unit, displaying live Baseline vs Simulated KPIs and resulting plans.
- **Verification (`backend/tests/test_genai_ml.py`)**
  - Added `test_what_if_planner_simulator_and_rbac` and `test_frontend_pure_api_no_legacy_mocks` (`31 passed` total).
