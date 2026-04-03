# DhanPulse Architecture — All-FastAPI

## The Core Idea

One Python codebase where research code IS production code. A strategy written
in a notebook runs directly in live trading. A feature computed during
backtesting uses the exact same function in real-time signal generation.

No porting between languages. No duplicate logic. No translation bugs.

---

## High-Level Structure

```
dhan-pulse/
│
├── app/                            # All application code
│   ├── main.py                     # FastAPI app factory, middleware, lifespan
│   │
│   ├── core/                       # Cross-cutting concerns
│   │   ├── config.py               # Pydantic BaseSettings (env-driven)
│   │   ├── database.py             # Async engine, session factory (lazy init)
│   │   ├── errors.py               # AppException, error codes, global handlers
│   │   ├── logging.py              # structlog setup, correlation IDs
│   │   ├── security.py             # JWT verification, security headers, rate limiting
│   │   └── constants.py            # Enums, market hours, thresholds
│   │
│   ├── domain/                     # Pure data models (NO logic, NO I/O)
│   │   ├── stock.py                # Stock, Sector
│   │   ├── candle.py               # Candle, OHLCVData, MarketDataResponse
│   │   ├── prediction.py           # Prediction, Signal, Direction
│   │   ├── outcome.py              # Outcome, PredictionOutcome, MFE/MAE
│   │   ├── cost.py                 # TradeCost, CostModelConfig
│   │   ├── strategy.py             # Signal, StrategyResult
│   │   ├── portfolio.py            # Position, Portfolio, Trade
│   │   ├── risk.py                 # RiskCheck, RiskBreach, CircuitBreaker
│   │   ├── user.py                 # UserProfile, UserPreferences
│   │   └── enums.py                # DirectionType, ActualDirection, VIXLevel, etc.
│   │
│   ├── interfaces/                 # Protocol contracts (structural typing)
│   │   ├── data_provider.py        # IDataProvider (fetch candles)
│   │   ├── broker.py               # IBroker (place/cancel orders)
│   │   ├── strategy.py             # IStrategy (generate signals)
│   │   ├── feature.py              # IFeature (compute features)
│   │   ├── indicator.py            # IIndicator (compute indicator)
│   │   ├── model.py                # IModel (train/predict)
│   │   └── risk.py                 # IRiskManager (pre-trade checks)
│   │
│   ├── db/                         # Database layer
│   │   ├── models/                 # SQLAlchemy ORM models
│   │   │   ├── base.py             # Base model (id, created_at, updated_at)
│   │   │   ├── stock.py
│   │   │   ├── candle.py
│   │   │   ├── prediction.py
│   │   │   ├── prediction_outcome.py
│   │   │   ├── outcome.py          # Legacy
│   │   │   ├── daily_analytics.py
│   │   │   ├── user.py             # Profile, preferences, conviction filters
│   │   │   ├── watchlist.py
│   │   │   ├── alert.py
│   │   │   ├── portfolio.py        # Virtual + real positions
│   │   │   └── trade_journal.py
│   │   ├── session.py              # Lazy async engine + session factory
│   │   └── repositories/           # Data access layer
│   │       ├── base.py             # BaseRepository (async CRUD)
│   │       ├── stock.py
│   │       ├── candle.py
│   │       ├── prediction.py
│   │       ├── prediction_outcome.py
│   │       ├── outcome.py
│   │       ├── analytics.py
│   │       ├── user.py
│   │       ├── watchlist.py
│   │       ├── alert.py
│   │       ├── portfolio.py
│   │       └── trade_journal.py
│   │
│   ├── services/                   # Business logic
│   │   ├── market_data.py          # Fetch + validate + store candles
│   │   ├── prediction.py           # Generate signals using strategies
│   │   ├── outcome.py              # Legacy outcome tracking
│   │   ├── multi_horizon_outcome.py # Multi-horizon, cost-adjusted outcomes
│   │   ├── analytics.py            # Accuracy, stats, dashboards
│   │   ├── stock.py                # Stock CRUD, market overview
│   │   ├── vix.py                  # India VIX regime detection
│   │   ├── user.py                 # User profile, preferences
│   │   ├── watchlist.py            # Watchlist management
│   │   ├── alert.py                # Alert evaluation + notification
│   │   ├── portfolio.py            # Virtual + real portfolio
│   │   └── trade_journal.py        # Trade journal entries
│   │
│   ├── data_providers/             # External market data adapters
│   │   ├── dhan/
│   │   │   ├── client.py           # Dhan REST API client (httpx async)
│   │   │   ├── websocket.py        # Dhan WebSocket feed (real-time)
│   │   │   ├── provider.py         # DhanDataProvider (implements IDataProvider)
│   │   │   └── security_map.py     # Symbol → securityId mapping
│   │   ├── yahoo_finance.py        # Fallback provider
│   │   └── factory.py              # Provider factory
│   │
│   ├── indicators/                 # Technical indicator calculations
│   │   ├── base.py                 # BaseIndicator (implements IIndicator)
│   │   ├── vwap.py
│   │   ├── rsi.py
│   │   ├── ema_crossover.py
│   │   ├── volume_spike.py
│   │   ├── supertrend.py
│   │   ├── macd.py
│   │   ├── bollinger.py
│   │   ├── adx.py
│   │   ├── stochastic.py
│   │   └── registry.py            # IndicatorRegistry
│   │
│   ├── features/                   # ML feature engineering
│   │   ├── base.py                 # BaseFeature (implements IFeature)
│   │   ├── technical.py            # RSI, EMA, VWAP features
│   │   ├── opening_range.py        # 5/15/30-min ORB features
│   │   ├── volume.py               # Relative volume, spike, cumulative
│   │   ├── volatility.py           # ATR, VIX, intraday range
│   │   ├── vwap_features.py        # VWAP distance, slope
│   │   ├── cross_sectional.py      # Relative strength vs sector/index
│   │   ├── time_features.py        # Time of day, session, expiry flag
│   │   ├── context.py              # VIX regime, NIFTY direction
│   │   ├── global_context.py       # US market, crude oil, USD/INR
│   │   └── registry.py             # FeatureRegistry
│   │
│   ├── labels/                     # Label generation + cost model
│   │   ├── cost_model.py           # Indian market cost model (single source of truth)
│   │   └── label_generator.py      # Multi-horizon, cost-adjusted, MFE/MAE
│   │
│   ├── strategies/                 # Trading strategy families
│   │   ├── base.py                 # BaseStrategy (implements IStrategy)
│   │   ├── indicator_blend.py      # Current 5-indicator blend (baseline)
│   │   ├── orb.py                  # Opening Range Breakout
│   │   ├── trend_following.py      # EMA/VWAP continuation
│   │   ├── mean_reversion.py       # RSI/VWAP extreme reversion
│   │   └── catalog.py              # StrategyCatalog (registry, compare)
│   │
│   ├── ml/                         # Machine learning
│   │   ├── models/
│   │   │   ├── base.py             # BaseModel (implements IModel)
│   │   │   ├── lightgbm_model.py
│   │   │   ├── xgboost_model.py
│   │   │   └── catboost_model.py
│   │   ├── training/
│   │   │   ├── trainer.py          # Training pipeline
│   │   │   ├── walk_forward.py     # Walk-forward splitter
│   │   │   └── hyperparameter.py   # Optuna tuning
│   │   ├── scoring/
│   │   │   ├── scorer.py           # Score signals with trained model
│   │   │   ├── calibration.py      # Probability calibration
│   │   │   └── batch_scorer.py     # Batch-score, write to DB
│   │   └── experiments/
│   │       ├── runner.py           # MLflow experiment runner
│   │       ├── baseline.py         # Baseline evaluation
│   │       └── comparison.py       # Rule-only vs ML-filtered
│   │
│   ├── backtesting/                # Backtesting engine
│   │   ├── simulator.py            # Event-driven trade simulator
│   │   ├── evaluator.py            # Metrics: Sharpe, expectancy, drawdown
│   │   ├── slippage.py             # Slippage models
│   │   └── reports.py              # Performance reports
│   │
│   ├── engine/                     # Execution engine (Phase 8+)
│   │   ├── broker/
│   │   │   ├── dhan_broker.py      # Dhan API order execution (real)
│   │   │   └── paper_broker.py     # Paper trading (simulated)
│   │   ├── order_manager.py        # Order lifecycle
│   │   ├── position_manager.py     # Open positions, trailing stops
│   │   ├── risk_manager.py         # Pre-trade checks, limits, kill switch
│   │   └── reconciliation.py       # Expected vs actual fills
│   │
│   ├── scheduler/                  # Background jobs
│   │   ├── jobs.py                 # Job definitions
│   │   └── pipeline.py             # Market hours pipeline
│   │
│   ├── exceptions/                 # Domain-specific exceptions
│   │   ├── market_data.py          # DataProviderError, StaleDataError
│   │   ├── prediction.py           # InsufficientDataError
│   │   ├── execution.py            # OrderRejectedError, BrokerError
│   │   ├── risk.py                 # RiskLimitExceeded, CircuitBreakerTripped
│   │   └── validation.py           # InvalidCandleError, GapDetectedError
│   │
│   ├── api/                        # HTTP layer
│   │   ├── deps.py                 # Dependency injection + type aliases
│   │   ├── schemas/                # Pydantic request/response models
│   │   │   ├── predictions.py
│   │   │   ├── analytics.py
│   │   │   ├── stocks.py
│   │   │   ├── users.py
│   │   │   ├── backtest.py
│   │   │   └── common.py           # PaginatedResponse, ErrorResponse
│   │   └── v1/
│   │       ├── router.py           # Aggregates all sub-routers
│   │       ├── predictions.py
│   │       ├── analytics.py
│   │       ├── stocks.py
│   │       ├── market.py
│   │       ├── users.py
│   │       ├── watchlists.py
│   │       ├── alerts.py
│   │       ├── portfolio.py
│   │       ├── trade_journal.py
│   │       ├── strategies.py
│   │       ├── backtest.py
│   │       ├── admin.py
│   │       └── health.py
│   │
│   └── utils/                      # Shared utilities
│       ├── time.py                 # IST conversion, market hours
│       └── candle_validator.py     # OHLC checks, gap detection
│
├── notebooks/                      # Jupyter research notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_baseline_evaluation.ipynb
│   ├── 04_orb_research.ipynb
│   ├── 05_ml_training.ipynb
│   ├── 06_strategy_comparison.ipynb
│   └── 07_backtest_analysis.ipynb
│
├── alembic/                        # Database migrations
│   ├── env.py                      # Async migration environment
│   └── versions/                   # Migration files
│
├── tests/                          # Test suite
│   ├── unit/
│   │   ├── test_cost_model.py
│   │   ├── test_indicators.py
│   │   ├── test_features.py
│   │   ├── test_labels.py
│   │   ├── test_strategies.py
│   │   ├── test_candle_validator.py
│   │   └── test_risk_manager.py
│   ├── integration/
│   │   ├── test_repositories.py
│   │   ├── test_services.py
│   │   └── test_dhan_provider.py
│   └── api/
│       ├── test_predictions.py
│       ├── test_analytics.py
│       └── test_auth.py
│
├── data/                           # Local datasets (gitignored)
├── mlruns/                         # MLflow experiments (gitignored)
│
├── pyproject.toml                  # uv/poetry, ruff, mypy, pytest config
├── alembic.ini
├── Makefile                        # Common commands
├── .env.example
├── .pre-commit-config.yaml         # Pre-commit hooks
├── Dockerfile
└── docker-compose.yml              # PostgreSQL + API + pgAdmin
```

---

## Architecture Patterns (inspired by backend/ project)

### 1. Three-Layer Model Separation

Models exist in three places with distinct purposes:

```
domain/        → Pure Pydantic models. Business concepts. No DB, no HTTP.
                 Used everywhere: services, strategies, backtesting, ML.

db/models/     → SQLAlchemy ORM models. Map to database tables.
                 Used only by repositories.

api/schemas/   → Pydantic models for HTTP. Request validation, response shape.
                 Used only by route handlers.
```

**Why:** A `Prediction` in the domain layer has exactly the fields business
logic needs. The DB model may have extra columns (`created_at`, indexes). The
API schema may omit internal fields or add pagination. Keeping them separate
prevents database concerns from leaking into business logic.

**Conversion happens at boundaries:**

```python
# Repository: DB model → domain model
async def find_recent(self, ...) -> list[Prediction]:
    rows = await self.query(...)
    return [Prediction.model_validate(row) for row in rows]

# Route: domain model → API schema
@router.get("/predictions")
async def get_predictions(...) -> list[PredictionResponse]:
    predictions = await service.get_recent(...)
    return [PredictionResponse.from_domain(p) for p in predictions]
```

### 2. Protocol-Based Interfaces (Not ABC)

All abstractions use `Protocol` from `typing` instead of ABC:

```python
# app/interfaces/data_provider.py
from typing import Protocol
from app.domain.candle import MarketDataResponse

class IDataProvider(Protocol):
    @property
    def name(self) -> str: ...

    async def fetch_ohlcv(
        self, symbol: str, interval: str, count: int
    ) -> MarketDataResponse: ...

    async def fetch_multiple_ohlcv(
        self, symbols: list[str], interval: str, count: int
    ) -> list[MarketDataResponse]: ...

    def get_rate_limit_ms(self) -> int: ...
```

```python
# app/interfaces/strategy.py
class IStrategy(Protocol):
    @property
    def strategy_id(self) -> str: ...

    def generate_signals(
        self, candles: pd.DataFrame, features: pd.DataFrame
    ) -> list[Signal]: ...

    @property
    def required_features(self) -> list[str]: ...
```

```python
# app/interfaces/broker.py
class IBroker(Protocol):
    async def place_order(self, order: Order) -> OrderResult: ...
    async def cancel_order(self, order_id: str) -> bool: ...
    async def get_positions(self) -> list[Position]: ...
    async def get_order_status(self, order_id: str) -> OrderStatus: ...
```

**Why Protocol over ABC:**
- No inheritance required — any class with matching methods works
- Plays perfectly with mypy strict mode
- Easy to create test mocks without subclassing
- More Pythonic (duck typing formalized)

### 3. Structured Error Handling

```python
# app/core/errors.py
from enum import StrEnum

class ErrorCode(StrEnum):
    # Market data errors
    DATA_PROVIDER_ERROR = "DATA_PROVIDER_ERROR"
    STALE_DATA = "STALE_DATA"
    INVALID_CANDLE = "INVALID_CANDLE"

    # Prediction errors
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    NO_ACTIVE_STOCKS = "NO_ACTIVE_STOCKS"

    # Execution errors
    ORDER_REJECTED = "ORDER_REJECTED"
    BROKER_ERROR = "BROKER_ERROR"
    RISK_LIMIT_EXCEEDED = "RISK_LIMIT_EXCEEDED"
    CIRCUIT_BREAKER_TRIPPED = "CIRCUIT_BREAKER_TRIPPED"

    # General
    NOT_FOUND = "NOT_FOUND"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"

class AppException(Exception):
    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        details: list[dict] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details

# Global handler registered in main.py
@app.exception_handler(AppException)
async def app_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.code,
            "message": exc.message,
            "details": exc.details,
            "correlation_id": get_correlation_id(request),
        },
    )
```

Every API error returns a consistent JSON body with correlation ID for
tracing. Critical for a trading system where you need to trace exactly what
happened when an order fails.

### 4. Structured Logging with Correlation IDs

```python
# app/core/logging.py
import structlog

def setup_logging(environment: str = "development") -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            add_correlation_id,
            structlog.dev.ConsoleRenderer() if environment == "development"
            else structlog.processors.JSONRenderer(),
        ],
    )

# Middleware in main.py
@app.middleware("http")
async def correlation_id_middleware(request, call_next):
    correlation_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
    structlog.contextvars.bind_contextvars(correlation_id=correlation_id)
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = correlation_id
    return response
```

Every log line includes the correlation ID. Every response returns it. When
an order fails at 10:42 AM, you can grep one ID and see the entire chain:
signal → ML score → risk check → order → failure.

### 5. Dependency Injection with Type Aliases

```python
# app/api/deps.py
from typing import Annotated
from functools import lru_cache

@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    return PredictionService(
        stock_repo=StockRepository(),
        candle_repo=CandleRepository(),
        prediction_repo=PredictionRepository(),
        strategy_catalog=get_strategy_catalog(),
        feature_registry=get_feature_registry(),
    )

# Type aliases for clean route signatures
PredictionServiceDep = Annotated[PredictionService, Depends(get_prediction_service)]
StockServiceDep = Annotated[StockService, Depends(get_stock_service)]
DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
CurrentUserDep = Annotated[UserProfile, Depends(get_current_user)]
```

```python
# app/api/v1/predictions.py
@router.get("/predictions", response_model=list[PredictionResponse])
async def get_predictions(
    direction: DirectionType | None = None,
    min_conviction: float | None = None,
    limit: int = 20,
    service: PredictionServiceDep,          # Clean, typed
) -> list[PredictionResponse]:
    return await service.get_recent(direction, min_conviction, limit)
```

Services are constructed once (`@lru_cache`), reused across all requests.
DB sessions are per-request (yielded from async generator).

### 6. Lazy Database Initialization

```python
# app/db/session.py
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None

def _get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        from app.core.config import settings
        if not settings.database_url:
            raise RuntimeError("DATABASE_URL not configured")
        _engine = create_async_engine(
            settings.database_url,
            echo=settings.debug,
            pool_pre_ping=True,
            pool_size=10,
            max_overflow=20,
        )
    return _engine

async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    factory = _get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
```

App starts without a database connection. Engine created on first request.
Useful during development when you want to test non-DB features.

### 7. Async Everything

```python
# asyncpg instead of psycopg2
database_url: str = "postgresql+asyncpg://user:pass@host:5432/db"

# httpx instead of requests for Dhan API
async with httpx.AsyncClient() as client:
    response = await client.post(url, json=body, headers=headers)

# All repositories are async
async def find_recent(self, stock_id: str, count: int) -> list[Candle]: ...

# All services are async
async def generate_predictions(self) -> list[Prediction]: ...
```

---

## Data Flow Diagrams

### Flow 1: Live Data Ingestion (every 5 min, market hours)

```
Scheduler trigger
  → MarketDataService.fetch_and_store()
    → StockRepository.find_active()
    → DhanDataProvider.fetch_multiple_ohlcv()   # async httpx
    → CandleValidator.validate()                 # reject bad data
    → CandleRepository.bulk_upsert()             # async DB write
```

### Flow 2: Live Prediction Generation

```
Scheduler trigger (after data ingestion)
  → PredictionService.generate_predictions()
    → CandleRepository.find_recent(50)
    → IndicatorRegistry.compute_all(candles)
    → StrategyCatalog.generate_signals(candles, indicators)
      → [list of Signal objects with entry, stop, target]
    → FeatureRegistry.compute_all(candles)        # same features as research
    → MLScorer.score(signals, features)            # same model as research
    → Filter: keep where ml_score > threshold
    → PredictionRepository.create_many(predictions)
```

### Flow 3: Research / Backtesting (notebooks)

```python
from app.features.registry import get_default_registry
from app.labels.cost_model import calculate_trade_cost
from app.strategies.orb import ORBStrategy
from app.backtesting.simulator import Simulator

# Same code as production — no porting
candles = load_from_parquet("data/nifty50_5min.parquet")
features = get_default_registry().compute_all(candles)
signals = ORBStrategy(range_minutes=15).generate_signals(candles, features)
results = Simulator(cost_model=calculate_trade_cost).run(signals, candles)
```

### Flow 4: Execution (Phase 8+)

```
PredictionService.generate_predictions()
  → RiskManager.pre_trade_check(signals)          # max positions, sector cap
  → PositionSizer.calculate_quantity(signal)
  → OrderManager.place_order(broker, signal, qty)
    → DhanBroker.place_order()                     # or PaperBroker
  → PositionManager.track(open_position)
    → ... monitor for stop/target/time exit ...
  → OrderManager.close_position()
  → Reconciliation.compare(expected, actual)
```

---

## Database Strategy

### Keep Supabase PostgreSQL

The database already exists with data and user accounts. We keep it.

- **Connection:** Direct PostgreSQL URL via `asyncpg` (not Supabase REST API)
- **Migrations:** Alembic (replaces Supabase migration files). Initialize
  against existing schema.
- **Auth:** Keep Supabase Auth. FastAPI verifies Supabase JWTs. Users
  authenticate via Supabase client → get JWT → send to FastAPI.

### Async driver

Use `asyncpg` (not `psycopg2`) for non-blocking DB operations. Connection
string format: `postgresql+asyncpg://user:pass@host:5432/db`

---

## Configuration

```python
# app/core/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # App
    app_name: str = "DhanPulse"
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    # Database
    database_url: str | None = None

    # Dhan API
    dhan_access_token: str = ""
    dhan_client_id: str = ""

    # Auth
    supabase_jwt_secret: str = ""

    # Market
    market_open: str = "09:15"
    market_close: str = "15:30"
    interval_minutes: int = 5

    # Cost model
    brokerage_per_order: float = 20.0
    min_profitable_move_pct: float = 0.10

    # ML
    model_path: str = "./ml_artifacts"
    mlflow_tracking_uri: str = "./mlruns"

    # Pipeline
    enable_pipeline: bool = False
    enable_execution: bool = False
    execution_mode: str = "paper"        # "paper" or "live"

    # Security
    allowed_origins: list[str] = ["http://localhost:3000"]
    rate_limit: str = "100/minute"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

settings = Settings()
```

---

## Security

```python
# app/core/security.py

# Rate limiting (slowapi)
limiter = Limiter(key_func=get_remote_address, default_limits=["100/minute"])

# Security headers (secure)
secure_headers = secure.Secure(csp=..., hsts=..., xfo=...)

# JWT verification (Supabase tokens)
async def get_current_user(token: str = Depends(oauth2_scheme)) -> UserProfile:
    payload = jwt.decode(token, settings.supabase_jwt_secret, algorithms=["HS256"])
    user_id = payload.get("sub")
    # ... load user from DB
```

---

## Middleware Stack (in main.py)

1. **CORS** — configurable origins
2. **Security headers** — CSP, HSTS, X-Frame-Options
3. **Rate limiting** — 100/min default, per-route overrides
4. **Correlation ID** — every request gets a UUID, all logs include it
5. **Logging** — structlog with JSON output in production

---

## Configuration Modes

| Mode | `ENABLE_PIPELINE` | `ENABLE_EXECUTION` | `EXECUTION_MODE` | What runs |
|------|------------------|-------------------|-----------------|-----------|
| API only | false | false | — | FastAPI routes only |
| Pipeline | true | false | — | API + data ingestion + predictions |
| Paper | true | true | paper | API + pipeline + simulated execution |
| Live | true | true | live | API + pipeline + real Dhan orders |
| Research | — | — | — | Notebooks (import from `app.*`) |

---

## Key Dependencies

```toml
[project]
dependencies = [
    # Web framework
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",

    # Database (async)
    "sqlalchemy[asyncio]>=2.0",
    "asyncpg>=0.30",
    "alembic>=1.14",

    # Data
    "pandas>=2.2",
    "numpy>=1.26",
    "pyarrow>=17.0",
    "pandas-ta>=0.3",

    # ML
    "lightgbm>=4.5",
    "xgboost>=2.1",
    "scikit-learn>=1.5",
    "mlflow>=2.16",

    # HTTP client (Dhan API)
    "httpx>=0.27",
    "websockets>=13.0",

    # Config + auth
    "pydantic-settings>=2.4",
    "python-jose[cryptography]>=3.3",

    # Scheduling
    "apscheduler>=3.10",

    # Logging + security
    "structlog>=25.0",
    "secure>=1.0",
    "slowapi>=0.1",

    # Research
    "duckdb>=1.1",
    "matplotlib>=3.9",
    "seaborn>=0.13",
    "jupyter>=1.1",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.3",
    "pytest-asyncio>=0.24",
    "pytest-cov>=5.0",
    "ruff>=0.6",
    "mypy>=1.11",
]
```

---

## Docker (Local Development)

```yaml
# docker-compose.yml
services:
  db:
    image: postgres:16
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-dhanpulse}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-dhanpulse}
      POSTGRES_DB: ${POSTGRES_DB:-dhanpulse}
    ports:
      - "5433:5432"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready"]

  api:
    build: .
    env_file: .env
    ports:
      - "8000:8000"
    depends_on:
      db:
        condition: service_healthy
    volumes:
      - ./app:/code/app    # Hot reload in dev

  pgadmin:
    image: dpage/pgadmin4:latest
    ports:
      - "5050:80"
```

**Note:** In production, we connect to Supabase PostgreSQL directly (no local
DB). Docker Compose is for local development only.

---

## Makefile

```makefile
.PHONY: dev test lint migrate

dev:
	uvicorn app.main:app --reload --port 8000

test:
	pytest tests/ -v --cov=app --cov-report=term-missing

lint:
	ruff check app/ tests/
	mypy app/

migrate:
	alembic upgrade head

format:
	ruff format app/ tests/
```

---

## What Happens to the Existing TypeScript Code?

The existing code is **not deleted**. It's retired gradually:

1. **Phase 1:** New FastAPI app stands up. Both serve APIs. Frontend can
   migrate endpoint by endpoint.
2. **Phase 2-3:** New endpoints cover all existing functionality. Edge
   Functions are deprecated.
3. **Phase 4+:** Edge Functions turned off. FastAPI is the sole backend.

The TypeScript code serves as the **specification** — we know exactly what
each API returns, what each service does, what each query looks like. The
Python version reproduces the same behavior with the same database.
