# Version 0.1 — Initial Release (Baseline MVP)

**Commit:** `6164b78` (`feat: initial v0.1 release of StockSense retail planner`)

## Overview
Baseline multi-branch retail inventory planner establishing the **Role-First UX**, **RBAC & branch isolation**, deterministic **transfer-vs-purchase rules**, **human-in-the-loop approval gate**, and initial **FastAPI + Docker** scaffolding.

## Features Included
- **Role-First Entry Screen (`frontend/index.html` + `api-mode.js`)**
  - Operations Manager (`karthika`, all branches, `10/10` permissions)
  - Branch Staff (`ravi`, Delhi branch only, `6/10` permissions)
  - Finance (`meera`, all branches read-only, `5/10` permissions)
- **Authentication & Server-Side RBAC (`backend/app/security.py`)**
  - PBKDF2 password hashing, JWT bearer tokens, permission dependencies (`require()`), branch-scope checks (`check_scope()`), and `GET /rbac/probe/{perm}`.
- **Deterministic Replenishment Planner (`backend/app/planner.py`)**
  - 10% safety buffer above 7-day forecast, inter-branch transfer prioritization when transfer cost (`Rs 45/unit`) < 25% of purchase cost, pending delivery deduction, and supplier MOQ (`50`) rounding.
- **Human-in-the-Loop Gate & Execution (`backend/app/services.py`)**
  - Proposals saved as `pending`; inventory moves only after `POST /proposals/{id}/decision` by Manager; Staff confirms inbound delivery via `POST /transfers/{id}/receive`.
- **Basic Forecasting, Policy Lookup & Guardrails**
  - 60-day synthetic in-memory seed (`seed.py`), Holt-Winters / weekday-profile forecast (`forecasting.py`), keyword/ChromaDB policy lookup (`rag.py`), prompt-injection & PII guardrails (`guardrails.py`), and audit logging (`audit_log`).
- **Docker & CI Baseline**
  - `docker-compose.yml` (PostgreSQL 16, FastAPI backend, nginx frontend) and `.github/workflows/ci.yml`.
