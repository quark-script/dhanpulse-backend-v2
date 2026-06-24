# Real-time Execution Loop (Issue #35)

**Phase 8 — Paper Trading.** Depends on #32 (sizing), #33 (risk), #34 (paper broker).

## Goal

Wire the live intraday pipeline: market-data ticks → strategy signals → ML
filter → risk check → position sizing → paper execution → decision logging,
runnable during market hours and comparable against a backtest.

## Core principle: decouple the loop from the live socket

The orchestrator consumes ticks through a single `on_tick(TickData)` entry
point. It does **not** own or import the live `DhanWebSocket` connection. That
makes the whole pipeline unit-testable with synthetic ticks and replayable for
#36's validation. The real `DhanWebSocket` is wired at the edge by a thin
driver that forwards `on_tick`.

## Pipeline

```
DhanWebSocket tick ─► ExecutionLoop.on_tick
   │
   ├─ broker.update_price(symbol, ltp)          # mark book; trigger resting fills
   ├─ check exits for active trades             # stop / target / (force-exit time)
   ├─ aggregator.add_tick(...) ──► bar closed? ─► strategy.generate_signals(candles)
   │                                                  │
   │                                                  ▼
   │                                   ScoreFilter.evaluate (ML, pluggable)
   │                                                  │ accepted
   │                                                  ▼
   │                                   RiskManager.check (#33)
   │                                                  │ passed
   │                                                  ▼
   │                                   PositionSizer.size (#32), capped by risk budget
   │                                                  │ qty > 0
   │                                                  ▼
   │                                   broker.place_order(MARKET)  +  register_open
   │
   └─ broker.flush() ─► reconcile new closed_trades ─► risk.register_close + DecisionLog
```

## Components (each its own module under `app/engine/live/`)

### `aggregator.py` — `TickAggregator`
Rolls ticks into fixed-interval OHLCV bars per symbol.
- `add_tick(symbol, price, timestamp, cumulative_volume=0) -> datetime | None`
  — returns the **open-time of the bar that just closed** when a tick rolls
  into a new bucket, else `None`. Bucket = timestamp floored to
  `interval_minutes`. Bar volume = delta of cumulative day-volume across the
  bar boundary.
- `candles(symbol) -> pd.DataFrame` — rolling window (`max_bars`, default 120)
  of closed bars, indexed by bar open time, columns `open/high/low/close/volume`.
Pure and synchronous; no I/O.

### `score_filter.py` — `ScoreFilter` Protocol + `PassThroughScoreFilter`
- `evaluate(signal, candles) -> ScoreResult(accepted, score, reason)`.
- Default `PassThroughScoreFilter`: `accepted=True, score=None`. **No live model
  loading in #35** — that is #29's deferred batch-scoring work. The seam lets ML
  drop in later without touching the loop.

### `decision_log.py` — `DecisionRecord`, `DecisionLog`, `DecisionAction`
Structured record per signal: timestamp, symbol, strategy_id, direction,
entry_price, ml_score, action (`ENTERED / BLOCKED_RISK / BLOCKED_SCORE /
NO_SIZE / REJECTED / EXIT`), reason, quantity, order_id, pnl. `DecisionLog`
appends, emits a structlog line, and exposes `records` + `to_dataframe()` for
the comparison report. Backs task 3 and feeds task 4.

### `loop.py` — `ExecutionLoop`
Owns the wiring. Constructor injects strategy, broker, risk, sizer, aggregator,
score_filter, decision_log, security_map, capital, run_id. Holds
`_active: dict[symbol, _ActiveTrade]` (side, stop, target, sector) so it manages
its **own exits** (no resting bracket/OCO orders — simpler and avoids the
net-position flip a stray resting stop would cause). Methods:
- `async on_tick(tick)` — mark, exit-check, aggregate, evaluate on bar close, flush, reconcile.
- `async square_off_all(now)` — close every active trade at market (3:15 deadline).
Exits: a long closes when `ltp <= stop` or `ltp >= target`; short mirrored;
all close at force-exit time. Entries are MARKET; sizing capped by
`RiskCheck.max_position_size`. `DirectionType.LONG→BUY`, `SHORT→SELL`.

### `scheduler.py` — `ExecutionScheduler`
Thin APScheduler lifecycle: start loop at 09:15, `square_off_all` at 15:15,
stop at 15:30, weekdays only, IST. No trading logic.

### `comparison.py` — `LiveBacktestComparison`
Task 4. Takes the live `DecisionLog` and a backtest result over the same bars;
produces a diff summary: entry-count agreement, realized-PnL delta, per-signal
match rate. **Scope boundary:** #35 ships this report generator; the actual
3-month run is #36.

## Testing
- `TickAggregator`: bucket rollover, OHLC correctness, volume delta, window trim.
- `ScoreFilter`: pass-through accepts; a stub reject path blocks.
- `DecisionLog`: records + dataframe shape.
- `ExecutionLoop` (synthetic ticks, in-memory broker/risk/sizer): entry on bar
  close, risk block, score block, no-size skip, stop/target exit, force square-off,
  flush reconciliation → `register_close`.
- `ExecutionScheduler`: registers the right jobs at the right times (no live socket).
- `LiveBacktestComparison`: diff math on a small fixture.

## Out of scope (→ #36)
Live model loading; the 3-month validation run; multi-symbol portfolio risk
beyond what RiskManager already enforces.
