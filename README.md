# DhanPulse

Intraday trading platform for Indian equities (NIFTY 50). Combines rule-based strategies, ML signal filtering, and execution management in a single Python/FastAPI codebase.

## What It Does

- Fetches real-time and historical OHLCV data from Dhan API
- Computes technical indicators (VWAP, RSI, EMA, Supertrend, etc.)
- Generates intraday trading signals using multiple strategies (ORB, trend following, mean reversion)
- Filters signals through ML models (LightGBM) for higher win rates
- Tracks prediction outcomes with cost-adjusted metrics
- Manages execution via Dhan broker API (paper and live modes)

## Tech Stack

- **Python 3.12+**, **FastAPI**, **Uvicorn**
- **SQLAlchemy 2.0** (async) + **asyncpg** + **Alembic**
- **pandas**, **numpy**, **pandas-ta**
- **LightGBM**, **XGBoost**, **scikit-learn**, **MLflow**
- **httpx** (async HTTP), **websockets**
- **structlog** (JSON logging with correlation IDs)
- **PostgreSQL** (Supabase)

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- PostgreSQL (local via Docker or remote Supabase instance)
- Dhan trading account + API credentials (for market data)

## Quick Start

```bash
# 1. Clone and enter the project
cd dhan-pulse

# 2. Copy environment config
cp .env.example .env
# Edit .env with your database URL, Dhan API keys, etc.

# 3. Install dependencies
make install
# Or with all extras (ML, research, dev tools):
make install-all

# 4. Run database migrations
make migrate

# 5. Start the development server
make dev
```

The API will be available at `http://localhost:8000`.

With `DEBUG=true`, Swagger docs are at `http://localhost:8000/docs`.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `DATABASE_URL` | Yes | PostgreSQL connection string (`postgresql+asyncpg://...`) |
| `DHAN_ACCESS_TOKEN` | For data | Dhan API access token |
| `DHAN_CLIENT_ID` | For data | Dhan client ID |
| `SUPABASE_JWT_SECRET` | For auth | JWT secret for token verification |
| `ENVIRONMENT` | No | `development` (default) or `production` |
| `DEBUG` | No | `true` enables Swagger docs and SQL echo |
| `ENABLE_PIPELINE` | No | `true` enables scheduled data ingestion + predictions |
| `ENABLE_EXECUTION` | No | `true` enables trade execution engine |
| `EXECUTION_MODE` | No | `paper` (default) or `live` |

See `.env.example` for the full list.

## Running with Docker

```bash
# Start PostgreSQL + API + pgAdmin
docker compose up -d

# API: http://localhost:8000
# pgAdmin: http://localhost:5050 (admin@dhanpulse.dev / admin)
# PostgreSQL: localhost:5433
```

## Make Commands

```bash
make install      # Install core dependencies
make install-all  # Install all extras (ml, research, dev)
make dev          # Start dev server with hot reload
make test         # Run tests with coverage
make lint         # Run ruff + mypy
make format       # Auto-format code
make migrate      # Run database migrations
make migrate-new MSG="description"  # Create new migration
```

## Project Structure

```
app/
  main.py              # FastAPI app factory, middleware, lifespan
  core/                # Config, database, errors, logging, security
  domain/              # Pure Pydantic models (no I/O)
  interfaces/          # Protocol-based contracts
  db/models/           # SQLAlchemy ORM models
  db/repositories/     # Data access layer (async CRUD)
  services/            # Business logic
  data_providers/      # Dhan API adapter
  indicators/          # Technical indicators
  features/            # ML feature engineering
  labels/              # Cost model + label generation
  strategies/          # Trading strategies (ORB, trend, mean reversion)
  ml/                  # LightGBM/XGBoost training and scoring
  backtesting/         # Event-driven simulator
  engine/              # Execution engine (broker, orders, risk)
  scheduler/           # Background jobs
  api/v1/              # FastAPI routes
  api/schemas/         # Request/response models
  utils/               # Time helpers, candle validation
alembic/               # Database migrations
tests/                 # pytest + pytest-asyncio
notebooks/             # Jupyter research notebooks
docs/                  # Architecture, implementation plan, roadmap
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/stocks` | List active NIFTY 50 stocks |
| GET | `/api/v1/predictions` | List recent predictions (filterable) |

More endpoints will be added as features are built.

## Configuration Modes

| Mode | Pipeline | Execution | What Runs |
|------|----------|-----------|-----------|
| API only | off | off | FastAPI routes only |
| Pipeline | on | off | API + data ingestion + predictions |
| Paper | on | paper | API + pipeline + simulated execution |
| Live | on | live | API + pipeline + real Dhan orders |

## Indian Market Specifics

- **Market hours:** 9:15 AM - 3:30 PM IST, Monday-Friday
- **Square off by:** 3:15 PM (before 3:30 close)
- **Cost model:** Brokerage (Rs 20/order) + STT + NSE charges + SEBI fee + stamp duty + GST
- **Min profitable move:** 0.10% (above ~0.07% cost floor)
- **Data source:** Dhan API (real-time + 5 years historical)

## Development

```bash
# Run tests
make test

# Lint and type check
make lint

# Format code
make format
```

## License

Private. Not for redistribution.
