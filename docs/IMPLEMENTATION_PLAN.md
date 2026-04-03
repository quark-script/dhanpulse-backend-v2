# DhanPulse Implementation Plan

## Why This Plan Exists

DhanPulse is currently a rule-based intraday signal generator using delayed
Yahoo Finance data. The roadmap
(`docs/INTRADAY_TRADING_PLATFORM_ROADMAP.md`) defines the full vision. This
document is the concrete step-by-step plan to get there — covering what to
build, what technology to use, and in what order.

No code should be written until the decisions in this plan are reviewed and
agreed upon.

---

## Decision 1: Architecture ---- DECIDED

### Decision: Single Python/FastAPI codebase

```
DhanPulse/
  dhan-pulse/               NEW — Python / FastAPI (replaces everything)
```

One codebase handles APIs, research, ML, backtesting, and execution.
Research code IS production code. No porting between languages.

The existing TypeScript/Supabase Edge Functions backend is retired gradually
as FastAPI endpoints replace each one. The Supabase PostgreSQL database is
kept — FastAPI connects directly. Supabase Auth is kept for user management.

Full architecture details: `docs/ARCHITECTURE.md`

### Why single codebase?

| Benefit | Detail |
|---------|--------|
| One language | Feature code in research = feature code in production. Zero porting bugs. |
| ML loads directly | `model.predict()` in the same process. No cross-service calls. |
| Simpler deployment | One service to deploy, monitor, debug. |
| Research to production | Strategy from a notebook runs directly in live trading. |
| WebSocket native | FastAPI handles Dhan real-time feeds and background tasks. |
| Persistent process | No cold starts, no 50s timeouts. Can hold WebSocket connections. |

---

## Decision 2: Data Source — Replacing Yahoo Finance

### Current problem

Yahoo Finance provides 15-minute delayed data. Every prediction generated
today is based on stale prices. This is the single biggest blocker.

### Recommendation: Dhan API as primary data source

| Provider | Real-time? | Historical intraday | Cost | API quality |
|----------|-----------|-------------------|------|-------------|
| **Dhan API** | Yes (WebSocket + REST) | Yes (5 years, 90-day chunks) | Free with Dhan account | Good, well-documented |
| Upstox API | Yes | Yes | Free with account | Good |
| Angel One SmartAPI | Yes | Yes | Free with account | Decent |
| Yahoo Finance | No (15-min delay) | Limited | Free | Unreliable |
| NSE direct feed | Yes | No intraday history | Expensive (licensing) | Best quality |

**Why Dhan:** The project is called DhanPulse. Dhan provides real-time data,
historical backfill, and order execution APIs — all needed for the full
roadmap. Using one provider for data AND execution simplifies the system.

### Backup provider

Upstox or Angel One as a secondary data source for validation and failover.
Not needed immediately — add in Phase 1 only if Dhan has reliability issues.

### What Dhan API provides

- **Intraday candles:** `POST /v2/charts/intraday` — OHLCV data, 1/5/15/25/60
  min intervals, max 90 days per request
- **Historical daily:** `POST /v2/charts/historical` — daily candles, max 5
  years
- **Market feed (WebSocket):** Real-time tick data, quotes, order book
- **Order APIs:** Place, modify, cancel orders (for Phase 9)
- **Portfolio APIs:** Holdings, positions, funds (for Phase 9)
- **Rate limits:** 5 requests/sec for data APIs, 100K requests/day

### Decision needed

- **Do you have a Dhan trading account?** API access requires one.
- **Confirm Dhan as primary** or prefer a different broker API.
- If no Dhan account exists, this is the first action item before any
  development.

---

## Decision 3: Python Tech Stack

### Recommendation

| Category | Library | Why |
|----------|---------|-----|
| **Package manager** | `uv` | Fastest Python package manager, replaces pip/poetry |
| **Data manipulation** | `pandas` + `numpy` | Industry standard, well-supported |
| **Technical indicators** | `pandas-ta` | 130+ indicators, pandas-native, actively maintained |
| **ML models** | `LightGBM` (primary), `XGBoost`, `CatBoost` | Tree models are the right first choice for tabular financial features. Fast to train, interpretable, handle mixed types. |
| **ML utilities** | `scikit-learn` | Preprocessing, evaluation metrics, calibration |
| **Experiment tracking** | `MLflow` | Lightweight, self-hosted, tracks experiments + models |
| **Research queries** | `DuckDB` | Blazing fast analytical queries on parquet files |
| **Dataset format** | `parquet` (via `pyarrow`) | Columnar, compressed, fast to read |
| **Database access** | `SQLAlchemy` + `psycopg2` | Direct PostgreSQL connection to Supabase |
| **Backtesting** | `vectorbt` (research phase) | Fast vectorized backtesting for rapid iteration |
| **Notebooks** | `Jupyter` | Interactive research and visualization |
| **Visualization** | `matplotlib` + `seaborn` | Standard plotting |
| **Testing** | `pytest` | Standard Python testing |
| **Linting** | `ruff` | Fast, replaces flake8/isort/black |

### What we are NOT using initially

| Library | Why not yet |
|---------|------------|
| PyTorch / TensorFlow | Deep learning comes later. Tree models first. |
| Backtrader / Zipline | Too heavy. vectorbt is faster for research. Custom simulator for production. |
| Airflow / Dagster | Overkill early on. Simple cron + scripts first. |
| Grafana / Prometheus | Not needed until paper trading (Phase 8). |
| TA-Lib | Requires C library installation. pandas-ta is pure Python and easier. |
| tsfresh | Auto-generates thousands of features. Noisy for financial data. Manual feature design is better. |

### Decision needed

- **Confirm or adjust** the Python stack.
- Any libraries you specifically want to include or exclude?
- `uv` vs `poetry` preference?

---

## Decision 4: ML Approach

### Starting point: Tree models as signal filters

The ML layer does NOT replace the rule-based system. It acts as a **quality
filter** on top of existing strategy signals.

```
Strategy signals (ORB, trend, etc.)
  → ML model scores each signal (probability of profit)
  → Only high-probability signals pass through
  → Those become actionable trades
```

### Why this approach?

- Safer than replacing all rules with a black-box model
- Rule-based strategies provide interpretable entry/exit logic
- ML adds the "should we take this trade?" decision
- If ML degrades, fall back to rules only

### Model types to evaluate

| Model | Task | Input | Output |
|-------|------|-------|--------|
| **LightGBM binary classifier** | Signal filter | Features at signal time | Probability of profitable trade |
| **LightGBM regressor** | Return prediction | Features at signal time | Expected net return (%) |
| **XGBoost ranker** | Trade ranking | Features for all candidates | Rank of which signal to take |
| **CatBoost classifier** | Ensemble member | Same as LightGBM | Probability (for ensemble) |

### Training methodology

- **Walk-forward validation** — train on 3 months, validate on next 1 month,
  roll forward. Never random splits. Never future data.
- **Target variable** — net return after Indian market costs (not raw
  direction). A trade that moves 0.04% "correctly" is labeled as a LOSS
  because costs eat the profit.
- **Calibration** — model probabilities must be calibrated (isotonic
  regression) so "80% confident" actually means ~80% win rate.

### What NOT to do first

- No deep learning (LSTM, Transformer) until tree models plateau
- No reinforcement learning until the system is proven profitable with
  supervised learning
- No auto-ML — manual feature engineering first
- No real-time online learning — batch retrain monthly

### Decision needed

- **Confirm** ML-as-filter approach vs ML-as-primary-signal-generator.
- Comfortable with tree models first, or want to explore other approaches?

---

## Decision 5: Strategy Families

### Strategies to implement (in priority order)

#### 1. Opening Range Breakout (ORB) — HIGHEST PRIORITY

The most established intraday strategy for Indian markets.

- Wait for first 5/15/30 minutes after 9:15 AM
- Record the high and low of that range
- If price breaks above range high with volume → LONG
- If price breaks below range low with volume → SHORT
- Stop loss: opposite side of the range
- Target: 1.5x or 2x the risk

Why first: simple, well-studied, clear entry/exit, works on NSE, easy to
backtest honestly.

#### 2. Trend Following (EMA/VWAP Continuation)

- Enter in the direction of the established trend
- Confirmations: EMA crossover, price above/below VWAP, Supertrend direction,
  ADX > 25
- Stop: below Supertrend line or ATR-based
- Target: 2x stop distance

#### 3. Mean Reversion (RSI/VWAP Extreme Reversion)

- Enter when price is extended far from VWAP with RSI at extremes
- Target: reversion back to VWAP
- Only in low-VIX, non-trending environments

#### 4. Current Indicator Blend (Existing System)

- Keep the existing 5-indicator weighted blend as a baseline strategy
- Evaluate it honestly under real costs (it will likely underperform)
- Use as comparison benchmark for new strategies

#### 5. Relative Strength / Sector Momentum (Later)

- Select the strongest stocks in the strongest sectors
- Requires cross-sectional data — more complex, add after ORB is proven

### Decision needed

- **Confirm** ORB as the first strategy to formalize.
- Any other strategies you want to prioritize?
- For ORB: prefer 5-min, 15-min, or 30-min opening range? (We can test all
  three, but need a default.)

---

## Decision 6: Feature Families

Features are the inputs to ML models and strategy filters. These are computed
from raw market data.

### Feature families to build

| Family | Examples | Data source |
|--------|----------|-------------|
| **Technical indicators** | RSI (7, 14), EMA (9/21), VWAP, Supertrend, MACD, Bollinger Bands, ADX, Stochastic | Candle data |
| **Volatility** | ATR, India VIX level, intraday range (H-L)/O, Bollinger width | Candle + VIX data |
| **Opening range** | 5/15/30-min range high, low, width, breakout direction, distance from boundary | Candle data (first N minutes) |
| **Volume** | Relative volume (vs 20-day avg at same time), volume spike, cumulative volume | Candle data |
| **VWAP-relative** | Distance from VWAP as % of ATR, time above/below VWAP, VWAP slope | Candle data |
| **Cross-sectional** | Relative strength vs sector, vs NIFTY 50, rank within sector | Multi-stock data |
| **Market context** | NIFTY direction, advance/decline ratio, FII/DII flow, PCR | NSE broad data |
| **Global context** | US market prev close %, GIFT Nifty gap, crude oil %, USD/INR % | External data |
| **Time features** | Minutes since open, session segment, day of week, expiry day flag | Clock |
| **Options-derived** | Nifty/Bank Nifty PCR, max pain, OI concentration | Options chain data |

### India-specific features (not in generic systems)

- **India VIX** — single best regime indicator for NSE
- **FII/DII flows** — institutional money direction
- **PCR** — put-call ratio for sentiment
- **Expiry day flag** — weekly Thursday / monthly last Thursday behavior
  differs significantly
- **Pre-open auction data** — 9:00-9:08 AM price discovery

### Decision needed

- **Confirm** the feature families above.
- Any features you specifically want or don't want?
- For options-derived features: do you want to include these in Phase 3, or
  defer to a later phase? (Requires additional data sourcing.)

---

## Decision 7: Label Design

Labels are what ML models learn to predict. Getting this wrong means the model
optimizes for the wrong thing.

### Current label (broken)

The current system labels a move as UP if price changes > 0.05% after 5
minutes. This threshold is BELOW the round-trip cost (~0.06-0.08%), meaning
every "correct" prediction can still lose money.

### Proposed labels

| Label | What it measures | Use case |
|-------|-----------------|----------|
| `return_Nm` | Raw % return after N minutes (N = 5, 10, 15, 30, 60) | Basic directional analysis |
| `net_return_Nm` | Return after subtracting round-trip costs | The REAL label — what matters for profit |
| `mfe_Nm` | Max Favorable Excursion — best % move in signal direction within N min | How good could this trade have been? |
| `mae_Nm` | Max Adverse Excursion — worst % move against signal within N min | How much pain did this trade cause? |
| `hit_target_RR` | Did MFE reach target before MAE hit stop? (at 1:1, 1.5:1, 2:1 R:R) | Realistic trade outcome simulation |
| `time_to_mfe` | How quickly was the best move reached? | Trade duration optimization |
| `cost_adjusted_direction` | UP/DOWN/FLAT after costs (min 0.10% move) | Classification target for ML |

### Primary ML target

`net_return_15m` — the cost-adjusted return 15 minutes after signal. This is
the recommended default because:
- 15 minutes is enough for a meaningful move
- Not so long that regime changes invalidate the signal
- After costs, this separates real opportunities from noise

### Decision needed

- **Confirm** multi-horizon labels with cost adjustment.
- Preferred primary horizon: 15 minutes? Or different?
- Stop-loss assumption for target/stop labels: ATR-based? Fixed percentage?

---

## Decision 8: Cost Model Parameters

Every backtest and every label must use the real Indian market cost structure.

### Cost table (Dhan intraday equity on NSE)

| Component | Rate | Applied to |
|-----------|------|-----------|
| Brokerage | Rs 20/order or 0.03%, whichever is lower | Each leg (buy + sell) |
| STT | 0.025% | Sell turnover only |
| NSE Transaction Charges | 0.00325% | Total turnover |
| SEBI Turnover Fee | 0.0001% | Total turnover |
| Stamp Duty | ~0.003% | Buy turnover (varies by state) |
| GST | 18% | On (brokerage + transaction charges) |

### Estimated round-trip cost

For a typical NIFTY 50 stock trade (~Rs 2,500 price, 100 shares):
- **Total cost: ~Rs 80-100**
- **As percentage: ~0.06-0.08%**

### Minimum profitable move threshold

**0.10%** — set above the cost floor with some margin. Any signal predicting
a move smaller than this is not actionable.

### Decision needed

- **Confirm** the cost rates above match your Dhan account.
- What state are you in? (Stamp duty varies — Maharashtra is higher, many
  states are ~0.003%.)
- Typical trade size? (Affects whether flat Rs 20 or 0.03% cap applies.)

---

## Decision 9: Validation Methodology

How we test strategies and models to ensure they'll work in live trading.

### Walk-forward validation

```
|--- Train (3 months) ---|--- Validate (1 month) ---|
                    |--- Train (3 months) ---|--- Validate (1 month) ---|
                                        |--- Train (3 months) ---|--- Validate ---|
```

- Train on historical data
- Validate on the NEXT chronological period (never seen during training)
- Roll forward and repeat
- Report average performance across all validation windows

### Why not random train/test splits?

Financial data is sequential. Random splits create **data leakage** — the
model sees future patterns during training. Walk-forward prevents this by
construction.

### Regime testing

Test across different market conditions separately:
- Bull market (2021, late 2023-2024)
- Bear market (2022)
- High volatility (COVID crash 2020, Feb 2022)
- Range-bound / low volatility periods
- Expiry weeks vs non-expiry weeks

### Metrics to report

| Metric | What it measures | Minimum bar |
|--------|-----------------|-------------|
| Expectancy per trade | Average net profit per trade | > 0 (positive) |
| Profit factor | Gross profit / gross loss | > 1.3 |
| Win rate | % of profitable trades | > 45% |
| Avg win / avg loss | Reward-to-risk ratio | > 1.2 |
| Max drawdown | Largest peak-to-trough decline | < 10% of capital |
| Sharpe ratio | Risk-adjusted return | > 1.0 annualized |
| Max consecutive losses | Worst losing streak | < 8 |

### Decision needed

- **Confirm** walk-forward with 3-month train / 1-month validate.
- Or prefer different window sizes?
- What maximum drawdown is acceptable to you?

---

## Decision 10: Execution Architecture ---- DECIDED

The execution engine runs inside the same FastAPI codebase as everything else.
It is a background process within the FastAPI application that activates during
market hours.

No separate service needed. The engine module (`engine/`) contains the broker
adapter, order manager, position manager, and risk manager. It uses the same
strategies, features, and ML models as the rest of the codebase.

See `docs/ARCHITECTURE.md` for the full engine module design.

---

## Phased Implementation Plan

### Phase 0: Alignment (1-2 days)

**Goal:** Finalize all decisions above. Set up Dhan API access.

| Step | What | Output |
|------|------|--------|
| 0.1 | Finalize all decisions in this document | Signed-off plan |
| 0.2 | Create Dhan account / obtain API credentials | API access token + client ID |
| 0.3 | Download Dhan scrip master CSV, extract security IDs for NIFTY 50 | Security ID mapping file |
| 0.4 | Test Dhan API connectivity (manual curl test) | Confirmed working API call |

**Exit criteria:** All decisions made. Dhan API returns data for one stock.

---

### Phase 1: Data Foundation (1-2 weeks)

**Goal:** Replace Yahoo Finance with Dhan API. Build trustworthy data layer.

| Step | What | Files affected |
|------|------|---------------|
| 1.1 | Create Indian market cost model utility | NEW: `utils/cost-model.ts`, MODIFY: `config.ts` |
| 1.2 | Create Dhan security ID mapping | NEW: `config/dhan-security-map.ts` |
| 1.3 | Database migration: add `dhan_security_id` to stocks, `interval_minutes` to candles | NEW: migration SQL, MODIFY: type files |
| 1.4 | Build Dhan data provider adapter (implements `BaseDataProvider`) | NEW: `data-providers/dhan.ts`, MODIFY: `data-providers/index.ts` |
| 1.5 | Update market-data service to use stock symbol (not yahoo_symbol) | MODIFY: `services/market-data.service.ts` |
| 1.6 | Create candle validation framework | NEW: `utils/candle-validator.ts` |
| 1.7 | Build historical backfill edge function (handles 90-day API limit) | NEW: `functions/backfill-historical/index.ts` |
| 1.8 | Add Bank Nifty and India VIX to stock list | MODIFY: `seed.sql` |
| 1.9 | Create VIX service for regime detection | NEW: `services/vix.service.ts` |
| 1.10 | Update candle repository for multi-timeframe support | MODIFY: `repositories/candle.repository.ts` |
| 1.11 | Switch config to DHAN provider, test full pipeline | MODIFY: `config.ts` |

**Exit criteria:**
- Real-time 5-min candles flowing from Dhan API for all 50 stocks
- At least 6 months of historical data backfilled
- India VIX data available
- Candle validation rejects bad data
- Yahoo Finance is fallback only

---

### Phase 2: Label and Dataset Redesign (1 week)

**Goal:** Replace simplistic 5-min direction labels with cost-adjusted,
multi-horizon, path-aware labels.

| Step | What | Files affected |
|------|------|---------------|
| 2.1 | Database migration: `prediction_outcomes` table with MFE/MAE, cost-adjusted fields | NEW: migration SQL |
| 2.2 | Create multi-horizon outcome service (5/10/15/30/60 min tracking) | NEW: service + repository + types |
| 2.3 | Update existing outcome threshold from 0.05% to 0.10% (cost floor) | MODIFY: `outcome.service.ts` |
| 2.4 | Add `feature_snapshot` and `strategy_id` columns to predictions | NEW: migration SQL, MODIFY: types |
| 2.5 | Update prediction service to store feature snapshots | MODIFY: `prediction.service.ts` |
| 2.6 | Wire multi-horizon tracking into track-outcomes function | MODIFY: `functions/track-outcomes/index.ts` |

**Exit criteria:**
- Every prediction has a feature snapshot stored
- Outcomes tracked at 5 horizons with MFE/MAE
- All outcomes include cost-adjusted net return
- Target/stop analysis (1:1, 1.5:1, 2:1 R:R) recorded

---

### Phase 3: Python Research Infrastructure (2-3 weeks)

**Goal:** Set up the research codebase. Build feature library, dataset
pipeline, walk-forward framework, and baseline evaluation.

| Step | What |
|------|------|
| 3.1 | Initialize Python project (`dhan-pulse-research/`) with `uv` and dependencies |
| 3.2 | Database connection layer (SQLAlchemy to Supabase PostgreSQL) |
| 3.3 | Feature base class and registry pattern |
| 3.4 | Implement technical indicator features (RSI, EMA, VWAP, MACD, BB, ADX, Supertrend, Stochastic) |
| 3.5 | Implement opening range features (5/15/30-min ORB) |
| 3.6 | Implement volume, volatility, VWAP-relative, time-of-day features |
| 3.7 | Implement cross-sectional features (relative strength vs sector/index) |
| 3.8 | Implement context features (VIX level, NIFTY direction) |
| 3.9 | Python cost model (port from TypeScript) |
| 3.10 | Label generator (multi-horizon, cost-adjusted, MFE/MAE) |
| 3.11 | Dataset builder: DB → features → labels → parquet export |
| 3.12 | Walk-forward splitter (configurable train/val windows) |
| 3.13 | Performance evaluator (expectancy, Sharpe, profit factor, drawdown, etc.) |
| 3.14 | MLflow experiment tracking setup |
| 3.15 | Baseline evaluation: run current indicator blend under real costs |
| 3.16 | Jupyter notebooks for data exploration and feature analysis |

**Exit criteria:**
- Python project runs, connects to DB, computes 20+ features
- Walk-forward framework generates correct non-leaking splits
- Baseline scorecard showing current system's REAL performance after costs
- (Expected: significantly worse than current metrics suggest)

---

### Phase 4: Strategy Expansion (2-3 weeks)

**Goal:** Formalize multiple strategy families, starting with ORB.

| Step | What |
|------|------|
| 4.1 | Strategy base class (generate_signals → list of Signal objects with entry/stop/target) |
| 4.2 | ORB strategy implementation (5/15/30-min range, volume confirmation, ATR stops) |
| 4.3 | Trend following strategy (EMA/VWAP continuation, ADX confirmation) |
| 4.4 | Mean reversion strategy (RSI/VWAP extreme reversion) |
| 4.5 | Port current indicator blend to Python as baseline strategy |
| 4.6 | Strategy catalog and comparison framework (backtest all, compare metrics) |
| 4.7 | Walk-forward backtest each strategy separately |
| 4.8 | Regime analysis per strategy (which works when?) |
| 4.9 | Port best-performing strategy (likely ORB) to TypeScript for production |

**Exit criteria:**
- 3+ strategy families backtested with walk-forward
- ORB fully characterized with clear entry/exit rules
- Strategy comparison table with honest out-of-sample metrics
- At least 2 strategies show positive expectancy after costs

---

### Phase 5: ML Ranking and Filtering (2-3 weeks)

**Goal:** Use ML to filter weak signals and rank candidates.

| Step | What |
|------|------|
| 5.1 | Build ML training dataset (join signals with feature snapshots) |
| 5.2 | Train LightGBM binary classifier (profitable vs not) |
| 5.3 | Train LightGBM regressor (expected net return) |
| 5.4 | Train XGBoost and CatBoost alternatives for ensemble |
| 5.5 | Probability calibration (isotonic regression) |
| 5.6 | Feature importance analysis and stability check |
| 5.7 | Compare: rule-only vs ML-filtered signals (out-of-sample) |
| 5.8 | Database migration: add `ml_score` and `ml_model_version` to predictions |
| 5.9 | Batch scoring pipeline (Python reads predictions, scores, writes back to DB) |
| 5.10 | Verify TypeScript API can rank predictions by ml_score |

**Exit criteria:**
- ML-filtered system outperforms rule-only system out-of-sample
- Feature importance shows sensible, stable features at top
- Calibrated probabilities match observed win rates
- Batch scoring writes to production database

---

### Phase 6: Realistic Backtesting (2 weeks)

**Goal:** Test complete trading logic with realistic Indian market simulation.

| Step | What |
|------|------|
| 6.1 | Build event-driven simulator (processes candles chronologically) |
| 6.2 | Implement slippage models (fixed, volume-proportional, time-dependent) |
| 6.3 | Full Indian cost model in simulation |
| 6.4 | Stop-loss and target-price monitoring on candle-by-candle basis |
| 6.5 | Time-based forced exit at 3:15 PM IST |
| 6.6 | Capital allocation and position sizing simulation |
| 6.7 | Portfolio constraint enforcement (max positions, sector caps) |
| 6.8 | Net performance reports with regime attribution |
| 6.9 | Test across multiple market periods (bull, bear, volatile, range) |

**Exit criteria:**
- Positive out-of-sample expectancy after ALL costs
- Drawdown < 10% of capital across test periods
- Performance stable across regimes (not just bull markets)

---

### Phase 7: Portfolio and Risk Engine (1-2 weeks)

**Goal:** Add capital awareness and loss protection.

| Step | What |
|------|------|
| 7.1 | Position sizing algorithms (fixed fractional, ATR-based, Kelly) |
| 7.2 | Pre-trade risk checks (max positions, sector cap, daily loss limit) |
| 7.3 | Circuit breakers (auto-stop on drawdown, consecutive losses) |
| 7.4 | Market-state kill switches (high VIX, data outage, SEBI circuit) |
| 7.5 | Time restrictions (no new trades 9:15-9:20, no new trades after 3:00 PM) |
| 7.6 | Risk dashboard and logging |

**Exit criteria:**
- No signal can bypass risk controls
- Position sizing improves risk-adjusted returns vs fixed sizing

---

### Phase 8: Paper Trading Platform (3+ months validation)

**Goal:** Validate everything on live market data without real money.

| Step | What |
|------|------|
| 8.1 | Set up persistent execution backend (NestJS or FastAPI) |
| 8.2 | Paper broker adapter (simulates Dhan order flow with slippage) |
| 8.3 | Real-time data via Dhan WebSocket |
| 8.4 | Live decision logging (signal → score → decision → fill → outcome) |
| 8.5 | Live-vs-backtest comparison reporting |
| 8.6 | Run for minimum 3 months across all market conditions |

**Exit criteria:**
- Paper performance within expected bounds of backtest
- System handles volatile days, low-volume days, expiry days
- No operational failures

---

### Phase 9: Controlled Live Deployment

**Goal:** Enter live trading with minimal risk.

| Step | What |
|------|------|
| 9.1 | Dhan API broker adapter (real orders) |
| 9.2 | Human approval mode (system suggests, human confirms) |
| 9.3 | Tiny capital deployment (1-2 positions max) |
| 9.4 | Order reconciliation (expected vs actual fills) |
| 9.5 | Incident response runbook |
| 9.6 | Gradual capital increase as confidence grows |

**Exit criteria:**
- Live behavior within expected risk bounds for 1+ month
- Slippage within modeled assumptions

---

### Phase 10: Continuous Improvement

**Goal:** Keep the system adaptive.

| Step | What |
|------|------|
| 10.1 | Monthly model retraining pipeline |
| 10.2 | Feature drift and model drift monitoring |
| 10.3 | Strategy performance leaderboard |
| 10.4 | Strategy retirement criteria (auto-flag underperformers) |
| 10.5 | Weekly/monthly performance review process |

---

## Dependency Graph

```
Phase 0 (Decisions + Dhan access)
  │
  v
Phase 1 (Data Foundation — Dhan API)
  │
  ├──> Phase 2 (Labels & Datasets)  ←─ can overlap with Phase 3
  │       │
  │       v
  │    Phase 3 (Python Research Infra)
  │       │
  │       v
  │    Phase 4 (Strategy Expansion)
  │       │
  │       v
  │    Phase 5 (ML Ranking)
  │       │
  │       v
  │    Phase 6 (Realistic Backtesting)
  │       │
  │       v
  │    Phase 7 (Portfolio & Risk)
  │       │
  │       v
  │    Phase 8 (Paper Trading)  ← minimum 3 months
  │       │
  │       v
  │    Phase 9 (Live Trading)
  │       │
  │       v
  │    Phase 10 (Continuous Improvement)
```

Phase 2 and Phase 3 can overlap: Python project setup can start as soon as
Phase 1 has data in the database.

---

## Open Questions Requiring Your Input

1. ~~Architecture?~~ **DECIDED: All-FastAPI single codebase.**
2. **Dhan account:** Do you have one? If not, this is step 0.
3. **Python stack confirmation** (uv, LightGBM, pandas-ta, MLflow, etc.)
4. **ORB as first strategy?** Preferred opening range duration?
5. **Primary ML target horizon:** 15 minutes?
6. **Cost model:** What state for stamp duty? Typical trade size?
7. **Max acceptable drawdown?**
8. **Walk-forward windows:** 3-month train / 1-month validate?
9. ~~Execution engine?~~ **DECIDED: FastAPI (same codebase).**
10. **Options data:** Include in Phase 3 or defer?

---

## Summary of First Actions (After Decisions)

1. Get Dhan API access and test connectivity
2. Build Dhan data provider (replace Yahoo Finance)
3. Backfill 6+ months of historical data
4. Implement cost model
5. Redesign labels with cost adjustment
6. Set up Python research project
7. Run baseline evaluation of current system under real costs
8. Formalize and backtest ORB strategy
