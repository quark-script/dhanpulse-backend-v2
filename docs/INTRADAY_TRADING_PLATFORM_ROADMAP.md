# Intraday Trading Platform Research And Roadmap

## Purpose

This document is a high-level research brief and implementation roadmap for
evolving DhanPulse from a rule-based signal generator into a robust intraday
trading platform for Indian equities (NSE/BSE). It is intentionally broad and
system-level so it can be reviewed by multiple AI tools and stakeholders before
implementation begins.

The goal is not only to improve prediction accuracy, but to build a platform
that can generate durable trading profits under real Indian market conditions
with strong controls, explainability, and operational reliability.

---

## Executive Summary

The current system is a useful starting point:

- 5-minute candle ingestion
- indicator-based signal generation (VWAP, RSI, EMA crossover, volume spike,
  supertrend)
- basic conviction scoring (-10 to +10)
- short-horizon outcome tracking (5-60 minutes)
- API exposure through Supabase Edge Functions
- user personalization, watchlists, virtual portfolio, trade journal

This is not yet sufficient for a production-grade intraday trading platform. A
profitable and durable system must solve across all of the following areas:

- market data quality and real-time feeds
- Indian market cost modeling
- label design
- feature engineering with India-specific context
- backtesting realism
- regime awareness
- model training and validation
- portfolio construction
- execution quality
- risk management
- monitoring and governance

The key principle is:

`Prediction quality alone does not create trading profits.`

A trading system becomes profitable when signal generation, position sizing,
execution, and risk controls work together under realistic live conditions.

---

## Critical Blocker: Real-Time Data

The current system fetches market data from Yahoo Finance, which provides data
with a 15-minute delay. For an intraday system generating signals on 5-minute
candles, this means every prediction is based on stale prices. This is not a
data quality issue. It is a fundamental validity issue.

No other improvement matters until this is resolved.

The primary data source must be the Dhan API (the project is called DhanPulse).
Dhan provides:

- real-time WebSocket market data feeds
- historical candle data
- order placement and management APIs
- portfolio and holdings APIs

Phase 1 of this roadmap is explicitly defined around this migration.

---

## Strategic Objective

Build a single platform that acts as the source of truth for intraday trading
decisions in Indian equities by combining:

- real-time market data from Dhan API (primary) with backup providers
- high-quality historical data and India-specific contextual data
- research-grade strategy development
- explainable rule-based and ML-based signal generation
- portfolio and execution controls
- continuous performance measurement
- strict operational and capital risk management

The main risk is not engineering complexity. It is false confidence. You can
build a very sophisticated system and still get poor live results if the
research, data quality, execution assumptions, and risk controls are weak.

The right approach is: build it as a trading research and decision platform
first, and only let it become a trading engine after it proves itself in paper
trading and controlled live conditions. If you skip that order, complexity will
hide errors instead of improving accuracy.

---

## Indian Market Cost Model

Every prediction and backtest must account for the actual cost of executing an
intraday trade on NSE. These costs are not trivial and define the minimum
profitable move size.

| Cost Component             | Rate                                         |
| -------------------------- | -------------------------------------------- |
| Brokerage (Dhan)           | Rs 20/order or 0.03%, whichever is lower     |
| STT (sell side only)       | 0.025%                                       |
| NSE Transaction Charges    | 0.00325%                                     |
| SEBI Turnover Fee          | 0.0001%                                      |
| Stamp Duty (varies)        | ~0.003%                                      |
| GST                        | 18% on (brokerage + transaction charges)     |

Estimated total round-trip cost: 0.05% to 0.08% per trade.

Implication: any prediction with an expected move under 0.10% is unprofitable
by default. The current system labels a move as UP if price change exceeds
0.05%, which is at or below break-even after costs. Labels and thresholds must
be redesigned with this cost floor in mind.

---

## Current State Assessment

Based on the current backend:

- predictions are generated from a fixed weighted combination of 5 technical
  indicators
- the outcome label is primarily based on short-horizon directional correctness
  (price up/down after 5 min with 0.05% threshold)
- market data comes from Yahoo Finance with 15-minute delay (unusable for live
  intraday)
- there is limited market-context awareness (only NIFTY direction and sector
  direction)
- there is no advanced research pipeline yet
- there is no realistic execution simulation layer yet
- there is no broker integration or live-trading control plane yet
- the architecture is Supabase Edge Functions, which has cold-start and timeout
  limitations for execution-critical paths
- the current architecture is suitable for a prototype, not a final trading
  platform

This is acceptable as a starting point. The right next step is not to patch
small logic in many places, but to define the target system and then build
toward it in phases.

---

## Core Principles

1. Real-time data before any prediction logic.
2. Data quality before model complexity.
3. Realistic labels (cost-adjusted) before optimization.
4. Walk-forward validation before live deployment.
5. Execution-aware research before capital allocation.
6. Risk management before automation.
7. Observability and traceability in every stage.
8. Human override and kill-switch support until the system proves itself.

---

## What "Profit-Focused" Actually Means

A profit-focused trading platform must optimize for:

- net expectancy after Indian market costs (brokerage, STT, charges, GST)
- stable performance across regimes (trending, ranging, volatile, event-driven)
- controlled drawdowns
- capital efficiency
- execution feasibility on NSE
- repeatability

It must not optimize only for:

- raw directional accuracy
- number of signals
- backtest equity curve without costs
- one-time parameter fit

Good metrics to optimize:

- profit factor (gross profit / gross loss)
- expectancy per trade (net of all costs)
- maximum drawdown (peak to trough)
- Sharpe ratio and Sortino ratio
- hit rate by regime
- average gain / average loss ratio
- slippage-adjusted returns
- capacity limits (can the strategy scale)

---

## Major Risk Areas

### 1. Data Risk

Risks:

- using delayed data feeds (current Yahoo Finance has 15-min delay)
- bad candles, missing candles, timestamp drift
- incorrect symbol mapping (NSE vs BSE vs Yahoo format)
- stale or delayed data presented as real-time
- inconsistent volume data
- corporate-action issues (splits, bonuses, dividends not adjusted)
- feed outages from primary provider
- pre-open session data gaps

Impact:

- invalid indicators
- misleading labels
- false model learning
- dangerous live decisions

Required controls:

- real-time data from Dhan API as primary provider
- backup provider (Upstox, Angel One, or NSE direct feed)
- feed validation rules (OHLC relationship checks, volume sanity)
- duplicate and gap detection
- data freshness checks (reject candles older than expected)
- anomaly alerting
- corporate action adjustment pipeline

### 2. Label Risk

Risks:

- oversimplified labels such as "up 0.05% after 5 minutes"
- labels that do not reflect tradable outcomes after costs
- labels that ignore stop-loss behavior and adverse excursion
- threshold below the cost floor (0.05% < 0.08% round-trip cost)

Impact:

- models can look accurate but lose money in every trade

Required controls:

- multi-horizon labels (5, 10, 15, 30 minutes)
- path-aware labels (did price hit target before stop?)
- MFE/MAE (Maximum Favorable/Adverse Excursion) tracking
- cost-adjusted expected value labels
- minimum threshold set above round-trip cost floor

### 3. Research Risk

Risks:

- lookahead bias
- leakage (future data leaking into features)
- survivorship bias (only testing on stocks that exist today)
- data snooping (testing too many hypotheses on same data)
- overfitting to one market period or regime

Impact:

- backtests that collapse in live trading

Required controls:

- strict train/validation/test splits by time (never random)
- walk-forward validation
- out-of-sample regime testing
- experiment tracking with version control
- multiple market period testing (bull, bear, sideways, high-vol)

### 4. Execution Risk

Risks:

- slippage between signal price and fill price
- latency from signal generation to order placement
- order rejection by broker or exchange
- partial fills
- spread expansion during volatile periods
- exit failure under volatility
- Edge Function cold starts adding latency

Impact:

- strong paper edge turning into weak or negative live expectancy

Required controls:

- realistic execution model in backtests (slippage by stock liquidity)
- persistent backend process for execution (not serverless)
- broker connectivity monitoring
- fallback logic for order failures
- order reconciliation between expected and actual fills
- execution-quality analytics per stock and time-of-day

### 5. Regime Risk

Risks:

- one strategy used in all market conditions
- poor behavior on news days, RBI policy days, earnings days
- poor behavior during reversals, trendless ranges, or opening volatility
- ignoring India VIX level as a regime signal

Impact:

- unstable profits and sudden drawdowns

Required controls:

- regime classification (trend, range, volatile, event-driven)
- India VIX-based regime thresholds
- strategy/model routing per regime
- dynamic thresholds
- exposure throttling on high-VIX or event days

### 6. Operational Risk

Risks:

- cron misfires or duplicate pipeline runs
- stale predictions served after market close
- race conditions between data fetch and prediction generation
- silent failures in Edge Functions
- inconsistent environment configs
- Supabase Edge Function cold starts and 50-second timeouts

Impact:

- bad decisions and loss of trust in the platform

Required controls:

- audit logs for every pipeline run
- idempotent jobs (safe to re-run)
- heartbeat monitoring
- replay support for failed runs
- environment/version tracking
- plan migration of execution paths to persistent backend

### 7. Risk Management Failure

Risks:

- large losses from a small set of failures
- over-allocation to correlated names (e.g., all banking stocks)
- ignoring sector concentration
- absence of kill switch
- trading through SEBI circuit breaker halts

Impact:

- capital damage even if prediction quality is decent

Required controls:

- portfolio constraints (max positions, sector caps)
- per-trade risk caps (max loss per trade as % of capital)
- daily loss limits (stop trading if daily loss exceeds threshold)
- max position count
- sector concentration limits
- circuit breakers (auto-stop on drawdown)
- market-state kill switches (halt on extreme VIX, circuit breaker events)

---

## Target End-State Platform

The end-state platform should contain the following layers.

### 1. Data Layer

Responsibilities:

- ingest real-time market data from Dhan API (primary)
- support backup provider (Upstox, Angel One, or direct NSE feed)
- normalize all symbols and timestamps to IST
- validate candles and volume integrity
- store historical data for research
- support multiple timeframes (1-min, 5-min, 15-min, daily)

Core data:

- OHLCV candles (real-time from Dhan, historical backfill)
- NIFTY 50, Bank Nifty, Nifty IT index data
- sector/index constituent lists
- India VIX (real-time)

India-specific contextual data:

- FII/DII daily flow data (buy/sell values from NSE)
- advance/decline ratio on NSE
- pre-open session data (9:00-9:08 AM price discovery auction)
- GIFT Nifty futures (pre-market direction indicator)
- Put-Call Ratio (PCR) for Nifty and Bank Nifty options
- Open Interest (OI) buildup/unwinding at key option strikes
- corporate announcement calendar (earnings, dividends, splits)
- RBI policy dates and major economic event calendar

Global context data:

- US market close (S&P 500, NASDAQ previous session)
- Asian market indicators (Hang Seng, Nikkei)
- crude oil prices (Brent, WTI — India is a major importer)
- USD/INR exchange rate movement
- US bond yields (10-year treasury)

Optional (later):

- news and sentiment feeds
- social media sentiment (Twitter/X, StockTwits)
- broker order book or tick data

### 2. Feature Layer

Responsibilities:

- compute reusable research and live-trading features
- support point-in-time correctness (no future data leakage)
- version feature definitions
- maintain feature importance tracking over time

Feature families:

Technical indicators:

- VWAP and VWAP deviation bands
- RSI (multiple periods)
- EMA/SMA crossovers (multiple period combinations)
- MACD
- Bollinger Bands
- Supertrend
- ADX (trend strength)
- Stochastic RSI

Volatility and range:

- ATR (Average True Range)
- intraday volatility (high-low range / open)
- India VIX level and change
- Bollinger Band width

Momentum and trend:

- rate of change (ROC)
- momentum slope
- higher-high / lower-low sequences
- trend duration

VWAP-relative features:

- distance from VWAP as % of ATR
- time spent above/below VWAP
- VWAP slope

Opening range features:

- 5-minute opening range (high, low, width)
- 15-minute opening range
- 30-minute opening range
- distance from opening range boundaries
- opening range breakout direction

Volume features:

- relative volume (current vs 20-day average at same time)
- volume spike detection
- cumulative volume vs expected
- delivery percentage (from NSE data)

Cross-sectional features:

- relative strength vs sector index
- relative strength vs NIFTY 50
- rank within sector by momentum
- rank within sector by volume

Market breadth and context:

- NSE advance/decline ratio
- number of stocks at day high/low
- sector rotation indicators
- FII/DII flow direction for the day
- PCR level and change

Options-derived features (even for equity trading):

- Nifty/Bank Nifty PCR
- max pain level
- OI concentration at strikes
- implied volatility skew

Higher timeframe alignment:

- daily trend direction
- weekly support/resistance proximity
- 15-min trend alignment with 5-min signal

Global context features:

- US market previous close change %
- GIFT Nifty gap vs previous close
- crude oil change %
- USD/INR change %

Time-of-day features:

- minutes since market open
- session segment (open, mid-morning, lunch, afternoon, close)
- day-of-week
- proximity to market close (urgency for exit)

Event features:

- is RBI policy day
- is earnings day for this stock
- is expiry day (Thursday for weekly, last Thursday for monthly)
- days until next major event

### 3. Label Layer

Responsibilities:

- create realistic training and evaluation targets
- all labels must be cost-adjusted using the Indian market cost model
- support multiple trading styles and horizons

Labels to generate:

- return after 5, 10, 15, 30 minutes (raw and cost-adjusted)
- hit target before stop (given defined R:R ratios like 1:1, 1.5:1, 2:1)
- Maximum Favorable Excursion (MFE) within window
- Maximum Adverse Excursion (MAE) within window
- cost-adjusted expected value (expected return minus round-trip cost)
- probability-adjusted direction (direction confidence)
- time-to-target (how quickly was the move realized)

Cost adjustment rule:

- minimum profitable move threshold: 0.10% (to clear ~0.06-0.08% round-trip)
- labels should encode net return, not gross return
- a "correct" prediction that moves 0.04% in the right direction is labeled
  as a loss, not a win

### 4. Research And Backtesting Layer

Responsibilities:

- test strategies and models under realistic Indian market assumptions
- compare alternatives honestly
- prevent all forms of leakage

Must support:

- walk-forward testing (train on past, validate on next window, roll forward)
- Indian market cost and slippage modeling (STT, brokerage, charges, GST)
- position sizing with realistic capital assumptions
- stop-loss and target simulation with intraday price paths
- multi-asset selection (pick best N from universe)
- daily and regime-based performance attribution
- separate testing across market regimes (trending, ranging, volatile)
- testing across different market periods (2020 crash, 2021 bull, 2022 bear,
  2023-2024 recovery)

### 5. Signal Layer

Responsibilities:

- generate candidate trades
- combine multiple strategies
- produce interpretable outputs with clear entry, stop, and target

Strategy families:

Opening Range Breakout (ORB):

- 5-minute ORB with volume confirmation
- 15-minute ORB for broader range
- 30-minute ORB for conservative entries
- this is the most established intraday strategy in Indian markets and should
  be the first strategy family implemented after the current indicator blend

Trend following:

- EMA/VWAP trend continuation
- supertrend-aligned entries
- momentum breakouts with ADX confirmation

Breakout:

- support/resistance breakouts
- volume-confirmed range breakouts
- consolidation breakouts (Bollinger Band squeeze)

Mean reversion:

- oversold/overbought reversals (RSI, Stochastic)
- VWAP reversion from extreme deviation
- Bollinger Band mean reversion

Relative strength:

- sector leader momentum
- relative strength vs NIFTY with sector alignment
- cross-sectional ranking plays

Market-context strategies:

- index-aligned continuation (trade in direction of NIFTY trend)
- VIX-regime-adjusted entries (tighter in high VIX, wider in low VIX)
- FII/DII flow-aligned direction

### 6. ML Layer

Responsibilities:

- convert raw features and signal candidates into probabilities or
  expected-value rankings
- calibrate confidence scores
- support ensembles
- serve models in production with acceptable latency

Possible model roles:

- probability of profitable move (after costs)
- expected return ranking across candidates
- expected stop-hit risk
- signal quality filter (accept/reject rule-based signals)
- regime classification

Recommended starting models:

- LightGBM, XGBoost, CatBoost for tabular prediction and ranking
- these are the right first choice because intraday features are tabular,
  tree models are fast to iterate, and they handle mixed feature types well
- sequence models (LSTM, Transformer) should come later, not first

Model serving architecture:

- train models in Python research environment
- export trained models via joblib/pickle or ONNX format
- serve predictions via Python FastAPI microservice
- or: pre-compute scores in batch during market hours and store in Supabase
- the TypeScript API layer reads scores from Supabase, not from models directly
- this keeps the serving layer simple and the research layer flexible

### 7. Portfolio Layer

Responsibilities:

- allocate capital across trade candidates
- control correlated exposure
- enforce risk budgets

Should handle:

- sector limits (max 2-3 positions in same sector)
- max concurrent positions (e.g., 5-8 for focused intraday)
- per-trade risk (max 1-2% of capital at risk per trade)
- gross exposure limits
- liquidity-aware allocation (avoid illiquid names)
- correlation control (avoid 5 banking stocks simultaneously)

### 8. Execution Layer

Responsibilities:

- convert trade decisions into broker actions via Dhan API
- handle order state transitions
- reconcile expected vs actual fills
- manage position lifecycle (entry, scale, exit)

Architecture requirement:

- execution must run on a persistent backend process (Node.js/NestJS or
  Python), NOT on Supabase Edge Functions
- Edge Functions have cold starts (100-500ms), 50-second timeouts, and cannot
  maintain persistent WebSocket connections
- the current codebase is already designed to be "migration-ready" for NestJS
- execution-critical paths must be migrated before live trading

Should support:

- paper mode (simulated fills with realistic slippage)
- staged live mode (small capital, limited positions)
- full live mode (with all risk controls active)
- Dhan API as primary broker adapter
- rejection handling and retry logic
- fallback cancel/replace flows
- order reconciliation

Position management:

- scaling in (add to winning position at predefined levels)
- scaling out (partial profit booking at targets)
- trailing stop algorithms (ATR-based, percentage-based)
- time-based exits (must square off before 3:15 PM IST, well before 3:30 close)
- event-based forced exits (halt on circuit breaker, extreme VIX spike)
- hard stop-loss always placed immediately after entry

### 9. Risk Layer

Responsibilities:

- protect capital and platform integrity

Controls:

- max daily loss (stop all trading if breached, e.g., 2% of capital)
- max drawdown from peak (e.g., 5% triggers review, 10% triggers halt)
- max loss per position (hard stop-loss, e.g., 0.5-1% of capital)
- max positions (e.g., 8 concurrent)
- sector concentration cap (e.g., max 30% in one sector)
- circuit breakers (auto-halt on N consecutive losses)
- market-state kill switches:
  - India VIX above threshold (e.g., VIX > 25)
  - SEBI circuit breaker halt on index
  - data feed outage detected
  - broker API errors exceeding threshold
- time-based restrictions:
  - no new entries in first 5 minutes (9:15-9:20 noise)
  - no new entries in last 30 minutes (after 3:00 PM)
  - force close all positions by 3:15 PM

### 10. Observability And Governance Layer

Responsibilities:

- make every prediction and trade auditable
- track model drift and infra failures

Should include:

- full decision trace (features → signal → model score → portfolio decision →
  order → fill → outcome)
- model version and config version per prediction
- feature snapshot at prediction time
- live-vs-backtest performance comparison
- alerting on: model degradation, data gaps, execution failures, risk breaches
- daily and weekly performance dashboards
- trade journal integration (link decisions to outcomes)

---

## Recommended Research Areas

These are the research themes that should be explored before or during
implementation.

### A. Indian Market Microstructure And Intraday Behavior

Research:

- pre-open auction behavior (9:00-9:08 AM price discovery mechanism)
- first 15-minute noise patterns on NSE
- VWAP dynamics and institutional participation patterns
- time-of-day liquidity changes (lunch lull, closing surge)
- spread and volatility expansion around events
- trend continuation vs reversal probabilities by session segment
- expiry day behavior (weekly Thursday, monthly last Thursday)
- SEBI circuit breaker impact on intraday strategies

Why:

- intraday behavior on NSE changes materially across the session
- Indian market has specific structural features (pre-open auction, T+1
  settlement, SEBI regulations) that differ from US/EU markets

### B. Regime Detection

Research:

- trend day vs range day classification using early-session features
- India VIX as a regime indicator (low VIX = range, high VIX = trend/volatile)
- volatility clustering
- event day behavior (RBI policy, earnings, global shock)
- index leadership and sector rotation patterns

Why:

- one static model is unlikely to remain robust across all conditions
- regime-aware position sizing alone can significantly improve results

### C. Cross-Sectional Selection

Research:

- how to rank the best few opportunities among NIFTY 50 names
- relative strength within sector and index
- liquidity filtering (avoid names with wide spreads)
- crowding and correlation exposure
- FII/DII flow concentration in specific sectors

Why:

- profits often come from selection quality, not just signal correctness
- picking the right 3-5 stocks matters more than generating 30 mediocre signals

### D. Target Design

Research:

- classification vs ranking vs expected-value prediction
- best holding window per strategy family (ORB may need 30-60 min, mean
  reversion may need 10-15 min)
- stop/target structures that preserve expectancy after Indian market costs
- R:R ratio optimization (1:1, 1.5:1, 2:1 target-to-stop ratios)

Why:

- the target determines what the model learns
- a model trained on "5-min direction" learns something very different from one
  trained on "hit 0.5% target before 0.3% stop"

### E. Robust Feature Design

Research:

- which features generalize across regimes
- which features decay quickly (momentum) vs persist (mean-reversion)
- feature importance stability over time
- India-specific features that add value (VIX, FII/DII, PCR)
- global context features that predict Indian market behavior

Why:

- many indicators look useful in-sample and disappear out-of-sample
- features specific to Indian market structure may be more durable than generic
  technical indicators

### F. Opening Range Breakout (ORB) Research

Research:

- optimal opening range period for NSE stocks (5, 15, or 30 minutes)
- volume confirmation thresholds for ORB signals
- ORB performance by stock liquidity and volatility
- ORB performance across regimes (trend day ORB works, range day ORB fails)
- combining ORB with higher-timeframe trend alignment

Why:

- ORB is the most well-established intraday strategy in Indian markets
- it has a clear, testable structure and is a strong first strategy to
  formalize and backtest properly

### G. Meta-Modeling

Research:

- using ML to filter rule-based signals (accept/reject)
- using ML to rank candidates (which signal to trade)
- calibration of confidence scores (is "80% confidence" actually 80%?)

Why:

- this is often safer than replacing all rule logic at once
- the current rule engine can remain as a signal generator while ML acts as a
  quality filter on top

### H. Execution And Slippage

Research:

- realized slippage by stock, time, and volatility on NSE
- limit order vs market order fill rates by stock liquidity
- trade size vs available liquidity at best bid/ask
- slippage models for backtesting (fixed, proportional, volume-dependent)

Why:

- strategy edge may depend heavily on execution quality
- a strategy that looks great with market orders may fail if you must use limit
  orders for illiquid names

### I. Portfolio Construction

Research:

- single-best trade vs basket of 3-5 trades
- concentration control and its impact on drawdowns
- dynamic capital allocation (increase after winning streak? decrease after
  losing streak?)
- Kelly criterion and fractional Kelly sizing

Why:

- portfolio rules can improve net results even when individual predictions are
  noisy
- proper position sizing is often the difference between a winning and losing
  system

---

## Tools To Use

Focused tool selection for a solo/small team. Avoid analysis paralysis.

### Research and Feature Engineering

- `Python 3.11+` as the research runtime
- `pandas` for data manipulation
- `numpy` for numerical computation
- `pandas-ta` or `TA-Lib` for indicator generation
- `DuckDB` for fast analytical queries on research datasets
- `parquet` files for research dataset storage

### Modeling

- `LightGBM` as the primary model (fast, handles tabular data well)
- `XGBoost` and `CatBoost` as alternatives for ensemble
- `scikit-learn` for preprocessing, evaluation, and utilities
- sequence models (PyTorch) only after tree models are proven

### Backtesting

- `vectorbt` for rapid research-phase backtesting
- custom event-driven simulator for realistic execution simulation (Phase 6)

### Experiment Tracking

- `MLflow` for experiment tracking, model registry, and metric comparison
- start simple, only add complexity when needed

### Orchestration

- simple cron jobs initially (Supabase scheduled functions)
- `Prefect` or `Dagster` only when pipeline complexity justifies it

### Application and Serving

- Supabase / PostgreSQL as the application database
- TypeScript / Supabase Edge Functions for user-facing APIs
- Python FastAPI microservice for model serving (when ML is added)
- NestJS for persistent execution backend (when live trading is added)

### Monitoring

- Supabase dashboard + custom analytics queries initially
- Grafana + Prometheus when operational complexity justifies it

### Broker

- Dhan API for market data and order execution (primary)
- evaluate Upstox or Angel One as backup data provider

---

## Recommended Technical Direction For DhanPulse

Keep the current backend as the serving and product API layer, but add a
dedicated research stack and plan for a persistent execution backend.

### Proposed architecture split

#### Existing TypeScript / Supabase layer

Use for:

- live data ingestion scheduling
- prediction serving APIs
- analytics APIs
- user-facing product logic (watchlists, preferences, alerts)
- read-only access to model scores

#### New Python research layer

Use for:

- historical dataset creation and management
- feature pipelines
- model training and evaluation
- backtesting and simulation
- experiment tracking
- probability calibration
- model serving via FastAPI (when ML is added)

#### New persistent execution backend (Phase 8+)

Use for:

- broker API integration (Dhan API WebSocket + REST)
- order placement and management
- position lifecycle management
- real-time risk monitoring
- execution reconciliation

Technology: NestJS (TypeScript) or Python FastAPI, running as a persistent
process (not serverless). The current codebase service layer is already
designed to be portable to NestJS.

#### Model serving strategy

When ML models are added:

- train in Python → save model artifacts (joblib/ONNX)
- option A: Python FastAPI service exposes scoring endpoint, TypeScript API
  calls it
- option B: batch-score candidates every N minutes, write scores to Supabase,
  TypeScript API reads from database
- option B is simpler and recommended for initial deployment
- option A is needed when real-time scoring latency matters

Why this split is sensible:

- Python ecosystem is significantly stronger for quant research and ML
- TypeScript remains strong for application APIs and platform logic
- persistent backend handles the latency and state requirements of execution
- this avoids forcing research into Edge Functions and execution into serverless

---

## Phased Roadmap

### Phase 0: Alignment And Research Framing

Objective:

- define the business and research standards before building

Deliverables:

- exact trading objective definitions (intraday equity on NSE, NIFTY 50
  universe, target holding period 15-60 minutes)
- metric definitions (expectancy, profit factor, max drawdown, Sharpe)
- Indian market cost model (brokerage, STT, charges, GST — as defined above)
- Dhan API evaluation and integration plan
- target architecture diagram
- tool selection decision record

Key questions to answer:

- target holding horizon (15-60 minutes? or variable by strategy?)
- cost assumptions (use the table above as baseline)
- maximum acceptable drawdown (e.g., 10% of capital?)
- paper-trading duration before live (minimum 3 months?)
- fully automated or human-in-loop at launch (human-in-loop recommended)

Exit criteria:

- one approved system design brief
- one approved metric and validation policy
- Dhan API access credentials obtained and tested

### Phase 1: Data Foundation

Objective:

- replace Yahoo Finance with real-time Dhan API data
- make historical and live data trustworthy

Scope:

- Dhan API integration for real-time market data (WebSocket + REST)
- Dhan API historical candle data backfill
- backup provider evaluation (Upstox, Angel One)
- candle validation framework (OHLC relationship, volume sanity, gap detection)
- point-in-time data model (no future leakage in stored data)
- multiple timeframe support (1-min, 5-min, 15-min, daily)
- IST timezone correctness throughout
- index data ingestion (NIFTY 50, Bank Nifty, India VIX)

Deliverables:

- Dhan API data provider adapter (replacing Yahoo Finance adapter)
- validated historical OHLCV repository (backfilled)
- gap and anomaly detection pipeline
- data quality checks on every ingestion
- feed health alerting

Exit criteria:

- real-time data flowing from Dhan API
- historical data backfilled for at least 1 year
- data quality checks passing consistently
- Yahoo Finance adapter retained only as emergency fallback

### Phase 2: Label And Dataset Redesign

Objective:

- create tradable targets for research and modeling
- all labels account for Indian market costs

Scope:

- multi-horizon return labels (5, 10, 15, 30 min)
- target-before-stop labels (1:1, 1.5:1, 2:1 R:R ratios)
- MFE/MAE tracking per prediction
- cost-adjusted net labels (subtract round-trip cost from returns)
- minimum profitable move threshold (0.10%)
- candidate signal snapshot storage (features at prediction time)
- research dataset export from Supabase/Postgres to parquet files

Deliverables:

- research dataset schema (parquet-based)
- label-generation pipeline
- point-in-time feature-label dataset
- dataset documentation (data dictionary)

Exit criteria:

- research dataset supports honest training and backtesting
- all labels are cost-adjusted
- no future data leakage in any label

### Phase 3: Research Infrastructure

Objective:

- build a repeatable experimentation system in Python

Scope:

- Python research workspace setup (inside or alongside the repo)
- feature library (compute all feature families defined above)
- experiment tracking with MLflow
- walk-forward validation templates
- baseline strategy evaluation (current indicator blend under realistic costs)
- DuckDB integration for fast research queries

Deliverables:

- Python project structure with dependency management
- feature computation library
- walk-forward validation framework
- experiment registry (MLflow)
- baseline scorecard: current rule-based system's true performance after costs

Exit criteria:

- every experiment is reproducible and comparable
- baseline performance is known honestly (likely worse than current metrics
  suggest once costs are included)

### Phase 4: Strategy Expansion

Objective:

- move beyond a single indicator blend to multiple independent strategies

Scope (in priority order):

1. Opening Range Breakout (ORB) family:
   - 5-min, 15-min, 30-min ORB
   - volume-confirmed breakouts
   - this is the highest-priority new strategy

2. Trend-following family:
   - EMA/VWAP continuation
   - supertrend-aligned entries
   - ADX-confirmed momentum

3. Mean-reversion family:
   - RSI/Stochastic oversold/overbought reversals
   - VWAP reversion from extreme deviation

4. Relative strength family:
   - sector-relative momentum
   - index-aligned continuation

5. Regime-specific threshold logic:
   - VIX-adjusted entry thresholds
   - trend-day vs range-day strategy selection

Deliverables:

- strategy catalog with clear entry, exit, stop, target rules
- candidate signal generator per strategy family
- performance by regime and session segment
- head-to-head comparison across strategies

Exit criteria:

- at least 3 independent strategy families with positive out-of-sample
  expectancy
- ORB strategy fully formalized and backtested

### Phase 5: ML Ranking And Filtering

Objective:

- use ML to improve selection quality and reduce weak trades

Scope:

- tabular models (LightGBM, XGBoost, CatBoost) on strategy + context features
- probability calibration (Platt scaling or isotonic regression)
- ranking of candidate trades (which signal to trade when multiple fire)
- expected-value modeling (predict net return, not just direction)
- feature importance analysis and stability tracking

Deliverables:

- baseline ML models trained with walk-forward validation
- comparison: rule-only vs ML-filtered signals (out-of-sample)
- calibrated confidence outputs
- feature importance report

Exit criteria:

- ML-filtered system outperforms rule-only system out-of-sample
- confidence calibration is reasonable (predicted probabilities match observed)

### Phase 6: Realistic Backtesting And Simulation

Objective:

- test end-to-end trading logic realistically under Indian market conditions

Scope:

- slippage models calibrated to NSE liquidity
- full Indian cost model (brokerage, STT, charges, stamp duty, GST)
- stop/target behavior with intraday price path simulation
- capital allocation logic
- portfolio constraints (sector, position count, correlation)
- daily risk rules (max loss, circuit breakers)
- time-based exit enforcement (square off by 3:15 PM)

Deliverables:

- event-driven simulation engine
- net-performance reports (after all costs)
- regime and attribution reports
- comparison: paper performance vs simulated performance

Exit criteria:

- positive out-of-sample expectancy after realistic costs across multiple
  market periods
- drawdown within acceptable limits

### Phase 7: Portfolio And Risk Engine

Objective:

- make the system capital-aware and loss-aware

Scope:

- position sizing (fixed fractional, Kelly, or ATR-based)
- correlation control (avoid concentrated sector bets)
- sector concentration limits
- daily loss controls
- circuit breakers (auto-stop after N consecutive losses or % drawdown)
- max positions enforcement

Deliverables:

- portfolio allocator
- pre-trade risk checks (reject trades that violate constraints)
- risk rule engine
- risk dashboard

Exit criteria:

- no strategy or signal can bypass core risk controls
- position sizing provably improves risk-adjusted returns vs fixed sizing

### Phase 8: Paper Trading Platform

Objective:

- validate live-operational behavior without capital risk

Scope:

- paper broker adapter (simulates Dhan API order flow)
- live decision logging (every signal, score, decision, simulated fill)
- order lifecycle simulation with realistic latency and slippage
- live-vs-backtest comparison
- persistent execution backend (NestJS or Python)

Deliverables:

- paper trading system running on live market data
- fill-quality reports
- operational reliability metrics
- live-vs-backtest drift report

Exit criteria:

- paper trading performance is within expected bounds of backtest for at least
  3 months
- system runs reliably through all market conditions (volatile days, low-volume
  days, expiry days)

### Phase 9: Controlled Live Deployment

Objective:

- enter live trading with controlled exposure via Dhan API

Scope:

- Dhan API broker integration for order execution
- small-size live deployment (minimal capital, 1-2 positions max initially)
- human approval mode initially (system suggests, human confirms)
- incident and rollback procedures
- regulatory compliance check (SEBI requirements for algo trading if applicable)

Deliverables:

- Dhan broker execution adapter
- live reconciliation workflows (expected vs actual fills, P&L)
- production monitoring and alerting
- incident response runbook

Exit criteria:

- live system behaves within expected risk and slippage bounds
- slippage is within modeled assumptions
- no unexpected operational failures over 1 month

### Phase 10: Continuous Improvement Loop

Objective:

- keep the platform adaptive and governed

Scope:

- model retraining cadence (weekly or monthly)
- drift monitoring (feature distribution drift, model performance drift)
- feature refresh review (add new features, retire decayed ones)
- strategy retirement and replacement (remove strategies that stop working)
- periodic cost model update (broker fees change)

Deliverables:

- weekly and monthly performance review process
- automated model-quality reports
- change approval workflow
- strategy performance leaderboard

Exit criteria:

- the platform can evolve without losing auditability or control

---

## Research Deliverables Checklist

The research program should eventually produce:

- data dictionary (all fields, sources, update frequencies)
- feature catalog (all features, computation logic, expected behavior)
- label catalog (all label types, cost adjustments, horizons)
- Indian market cost model (as defined above, updated when fees change)
- metric definitions (expectancy, profit factor, Sharpe, Sortino, max drawdown)
- regime taxonomy (trend, range, volatile, event-driven — detection criteria)
- backtest policy (walk-forward rules, no lookahead, cost inclusion)
- experiment tracking standard (MLflow conventions)
- execution assumption standard (slippage models per stock liquidity tier)
- Dhan API integration guide (endpoints used, rate limits, error handling)
- live risk policy (max loss, max drawdown, kill-switch criteria)
- kill-switch policy (when to halt, who can restart, what must be checked)
- model governance checklist (retrain criteria, drift thresholds, rollback plan)

---

## Prioritized Backlog

For a solo/small team, work should be prioritized strictly. This replaces a
traditional team workstream model.

Priority 1 (blocking everything else):

- Dhan API integration (real-time data)
- historical data backfill
- Indian market cost model implementation

Priority 2 (enables research):

- label redesign (cost-adjusted, multi-horizon)
- research dataset export pipeline
- Python research workspace setup

Priority 3 (improves predictions):

- feature library (India-specific + global context + ORB features)
- ORB strategy formalization and backtesting
- baseline strategy evaluation under realistic costs

Priority 4 (ML layer):

- walk-forward validation framework
- LightGBM signal filter/ranker
- experiment tracking

Priority 5 (execution readiness):

- portfolio and risk engine
- persistent execution backend
- paper trading system

Priority 6 (live):

- Dhan broker adapter for order execution
- controlled live deployment
- monitoring and continuous improvement

---

## Immediate Next Steps For This Repo

The most sensible next milestones, in order:

1. Obtain Dhan API access and test connectivity.
2. Build Dhan API data provider adapter (replace Yahoo Finance).
3. Backfill historical OHLCV data via Dhan API.
4. Implement Indian market cost model as a shared utility.
5. Redesign labels with cost-adjusted thresholds (minimum 0.10% move).
6. Add richer outcome tracking (multi-horizon, MFE/MAE).
7. Create research dataset export path from Supabase to parquet.
8. Set up Python research workspace alongside the repo.
9. Evaluate current rule-based strategy under realistic costs (likely sobering).
10. Build ORB strategy as first new strategy family.
11. Add India VIX and context features.
12. Prototype ML filtering and ranking.

---

## What Not To Do

- Do not optimize only for directional accuracy.
- Do not trust a strategy without realistic Indian market cost and slippage
  modeling.
- Do not use a single static model for all regimes without testing.
- Do not deploy automation before paper-trading proves operational stability
  for at least 3 months.
- Do not allow live trading without kill switches, drawdown controls, and full
  audit logging.
- Do not overfit on a small number of stocks or a single favorable market
  period.
- Do not use Yahoo Finance delayed data for any live prediction or signal.
- Do not run execution-critical paths on Supabase Edge Functions.
- Do not ignore Indian market-specific costs (STT, stamp duty, GST) in any
  backtest or label.
- Do not start with deep learning. Start with tree models on tabular features.

---

## Final Recommendation

It is possible to build a sophisticated intraday platform from this base. The
correct approach is to build a disciplined layered system:

1. Real-time data from Dhan API (replace Yahoo Finance immediately)
2. Trustworthy, validated historical data
3. Cost-adjusted, realistic labels
4. Strong research framework in Python
5. Multiple strategy families (starting with ORB)
6. ML ranking and filtering (tree models first)
7. Execution-aware simulation with Indian market costs
8. Portfolio and risk controls
9. Paper trading validation (minimum 3 months)
10. Staged live deployment via Dhan API

The strongest practical path for DhanPulse:

- retain Supabase and TypeScript for product and serving infrastructure
- introduce Python for research, backtesting, and ML
- plan a persistent NestJS or Python backend for execution
- use Dhan API as the primary data and execution provider
- build in phases with measurable exit criteria
- treat profitability as a system property, not a model property

If built in this order, complexity becomes an advantage. If built without this
order, complexity becomes a source of hidden failure.
