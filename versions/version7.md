# Version 0.7 — Production Persistence, PostgreSQL + Docker & Security Hardening

**Phase:** Phase 7 of 8

## Summary of Improvements over v0.6
Adds formal **Alembic** database migrations across all 12 tables, structured JSON request logging, production security hardening (removed hardcoded client password, fail-fast production config validation, JWT issuer/iat enforcement, login rate limiting, bounded uploads, HTTP security headers), and updated Docker + nginx reverse-proxy routing.

## New & Upgraded Features
- **Alembic Schema Migrations (`backend/alembic.ini`, `backend/alembic/env.py`, `backend/alembic/versions/0001_initial_schema.py`)**
  - Manages all 12 tables (`users`, `branches`, `suppliers`, `products`, `sales`, `inventory`, `events`, `proposals`, `transfers`, `agent_runs`, `chat_messages`, `audit_log`) for both SQLite and PostgreSQL.
  - Updated `backend/Dockerfile` to execute `alembic upgrade head` on container startup.
- **Security Hardening (`backend/app/security.py`, `backend/app/main.py`, `frontend/api-mode.js`)**
  - Removed hardcoded password literal from `frontend/api-mode.js`; added an account password input on the Role Sign-In screen verified server-side via PBKDF2 + JWT.
  - Added `validate_production_config()` to block `ENVIRONMENT=production` startup with weak `JWT_SECRET` or wildcard `CORS_ORIGINS`.
  - Added `iss: "stocksense"` + `iat` JWT claims, sliding-window login rate limiting (`429 Too Many Requests`), upload byte-size caps (`413 Payload Too Large`), and security response headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `X-Request-ID`).
- **Structured Observability & Health Check (`backend/app/logging_cfg.py`, `backend/app/main.py`)**
  - Added JSON access/application logging (`LOG_FORMAT=json`) with request IDs and latency (`duration_ms`).
  - Upgraded `GET /health` to verify live DB connectivity (`SELECT 1`) and return `503` if degraded.
- **Docker & Nginx Production Proxy (`frontend/nginx.conf`, `docker-compose.yml`, `.env.example`)**
  - Updated `nginx.conf` to proxy all Phase 2–6 API prefixes (`dataset`, `rag`, `evals`, `policies`, `models`, `planner`), set `client_max_body_size 10m`, and inject security headers.
  - Verified `docker compose config --quiet` and added `test_alembic_migration_creates_all_tables` + `test_security_hardening_headers_rate_limit_and_prod_check` (`33 passed` total).
