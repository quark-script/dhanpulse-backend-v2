# DhanPulse — Intraday Trading Platform for Indian Equities

## What This Project Is

A FastAPI-based intraday trading platform that predicts stock movements for
NIFTY 50 stocks on NSE. It combines rule-based strategies, ML signal filtering,
and execution management in a single Python codebase.

This is a REBUILD of an existing TypeScript/Supabase Edge Functions prototype.
The old codebase lives at `../dhan-pulse-backend/` and serves as the spec —
same database, same features, better architecture.

## Key Documents (READ THESE FIRST)

- `docs/ARCHITECTURE.md` — Full codebase architecture, module breakdown, data
  flows, patterns. **This is the blueprint for all code.**
- `docs/IMPLEMENTATION_PLAN.md` — Phased plan with decisions made and open
  questions.
- `docs/INTRADAY_TRADING_PLATFORM_ROADMAP.md` — Research roadmap, risk areas,
  strategy for building a profitable system.

## Architecture Summary

Single Python/FastAPI codebase. Research code IS production code.

```
app/
  core/           Config (Pydantic BaseSettings), DB, errors, logging, security
  domain/         Pure Pydantic models — NO logic, NO I/O
  interfaces/     Protocol-based contracts (structural typing, not ABC)
  db/models/      SQLAlchemy ORM models (async, asyncpg)
  db/repositories/ Data access layer (async CRUD)
  services/       Business logic
  data_providers/ Dhan API adapter (primary), Yahoo Finance (fallback)
  indicators/     Technical indicators (VWAP, RSI, EMA, Supertrend, etc.)
  features/       ML feature engineering (20+ feature families)
  labels/         Cost model + label generation
  strategies/     Trading strategies (ORB, trend following, mean reversion)
  ml/             LightGBM/XGBoost training, scoring, experiments
  backtesting/    Event-driven simulator with Indian cost model
  engine/         Execution engine — broker adapter, orders, risk (Phase 8+)
  scheduler/      Background jobs (APScheduler)
  exceptions/     Domain-specific errors with error codes
  api/v1/         FastAPI routes (thin layer, calls services)
  api/deps.py     Dependency injection (@lru_cache singletons, Annotated aliases)
  api/schemas/    Pydantic request/response models
notebooks/        Jupyter research (imports from app.*)
alembic/          Database migrations
tests/            pytest + pytest-asyncio
```

## Decisions Already Made

- **Architecture:** All-FastAPI single codebase (not multi-service)
- **Data source:** Dhan API (replaces Yahoo Finance 15-min delayed data)
- **Database:** Keep existing Supabase PostgreSQL, connect via asyncpg
- **Auth:** Keep Supabase Auth, verify JWTs in FastAPI
- **ML approach:** Tree models (LightGBM) as signal filters on top of
  rule-based strategies. NOT replacing rules with ML.
- **First strategy:** Opening Range Breakout (ORB)
- **Execution engine:** Inside same codebase (not separate service)
- **Abstractions:** Protocol-based (not ABC)
- **Error handling:** AppException + error codes + correlation IDs
- **Logging:** structlog with JSON output + correlation IDs
- **Async:** asyncpg, httpx, async services throughout

## Patterns to Follow

- **Three model layers:** domain/ (pure), db/models/ (ORM), api/schemas/ (HTTP)
- **Protocol interfaces** in interfaces/ — all swappable components
- **DI via deps.py** — `@lru_cache` for singletons, `Annotated` type aliases
- **Structured errors** — AppException with ErrorCode enum, global handlers
- **Correlation IDs** — every request, every log line
- **Lazy DB init** — app starts without database connection
- **API versioning** — /api/v1/ prefix
- **Cost model** — every label, backtest, and trade uses Indian market costs
  (brokerage + STT + charges + stamp duty + GST ≈ 0.06-0.08% round-trip)

## Indian Market Specifics

- **Market hours:** 9:15 AM - 3:30 PM IST, Monday-Friday
- **Noise windows:** 9:15-9:30 (opening), 2:30-3:30 (closing)
- **Must square off by:** 3:15 PM (before 3:30 close)
- **Min profitable move:** 0.10% (above ~0.07% cost floor)
- **Key indices:** NIFTY 50, Bank Nifty, India VIX
- **Costs:** Brokerage Rs 20/order (Dhan), STT 0.025% sell, NSE charges,
  SEBI fee, stamp duty, 18% GST

## Tech Stack

- Python 3.12+, FastAPI, Uvicorn
- SQLAlchemy 2.0 (async) + asyncpg + Alembic
- pandas, numpy, pandas-ta
- LightGBM, XGBoost, scikit-learn, MLflow
- httpx (async HTTP for Dhan API), websockets
- structlog, slowapi, secure
- pytest + pytest-asyncio, ruff, mypy strict

## Current Phase

**Phases 0-3 complete.** Phase 4 (Strategy Expansion) is next.
See `docs/IMPLEMENTATION_PLAN.md` for full phase breakdown.
Issues tracked at: https://github.com/quark-script/dhanpulse-backend-v2/issues

## Git Workflow

**Branch naming:** `phase-N/short-description` (e.g., `phase-4/strategy-base`)
**Commits:** Must reference issue numbers — `closes #21` or `refs #20`
**Work order:** One issue at a time, in dependency order within each phase.
**Need input?** Comment on the GitHub issue: `gh issue comment N --body "question"`
**PRs:** One PR per issue or per logical group within a phase, merged to main.

## Old Codebase Reference

The existing TypeScript backend at `../dhan-pulse-backend/supabase/` contains:
- 5 technical indicators (VWAP, RSI, EMA crossover, volume spike, supertrend)
- Prediction service with weighted conviction scoring (-10 to +10)
- Outcome tracking (5-60 min)
- User personalization (profiles, watchlists, alerts, virtual portfolio)
- 23 Edge Functions, 15 repositories, 8 services

Reproduce the same behavior in Python. Use it as the spec for what each API
endpoint returns and what each service does.
