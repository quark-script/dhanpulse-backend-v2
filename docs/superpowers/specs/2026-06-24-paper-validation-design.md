# Paper-Trading Validation (Issue #36)

**Phase 8 — Paper Trading, capstone.** Depends on #34 (broker), #35 (loop).

## Goal

Validate the live execution loop against the issue's three exit criteria across
varied market conditions. Since it is June 2026 with no future tape, "3 months
across market conditions" is realised as a **historical replay** over a
multi-month slice of the backfilled candle data, with days bucketed by condition.

## Approach

Replay each historical candle through the real `ExecutionLoop` (#35) as four
synthetic ticks (open → high → low → close) so the aggregator rebuilds bars and
intra-bar stop/target exits fire. Run the `BacktestEngine` over the same candles
in parallel and diff the two with `LiveBacktestComparison` (#35).

## Components

### `app/engine/live/validation.py`
- **`classify_day`** (pure): labels a day `expiry` (priority) / `volatile`
  (intraday range in top quartile) / `low_volume` (volume in bottom quartile) /
  `normal`. Thresholds derived from the window's own distribution.
- **`evaluate_criteria`** (pure): encodes the three exit criteria —
  1. `performance_within_bounds`: `|live_pnl - backtest_pnl|` within a tolerance
     band (`pnl_tolerance_pct` of backtest PnL + `abs_floor`);
  2. `no_operational_failures`: zero unhandled replay exceptions AND rejected-
     order rate ≤ `max_rejected_rate`;
  3. `edge_cases_handled`: every condition bucket failure-free.
- **`PaperTradingValidator.validate`**: wires the pure helpers to the loop and
  backtest. Replays a time-merged multi-symbol stream, squares off + resets the
  risk ledger at each day boundary, builds condition buckets, returns a
  `ValidationReport` (comparison, buckets, failure counts, criteria, `passed`).

### `scripts/paper_trading_validation.py`
CLI runner: loads a ~3-month window from the backfilled DB and prints the report.

## Testing
Pure helpers unit-tested directly (classification priority, each criterion's
pass/fail). One structural integration test replays synthetic candles end-to-end.
Validated for real against the local DB over 2026-01-20 → 2026-04-20, 5 symbols.

## Bugs found by the real smoke run (fixed via TDD)
1. **Unstamped symbol**: real strategies return signals with an empty `symbol`
   (the backtest engine stamps it; the loop did not) → orders had no mark price
   and were 100% rejected. Fix: the loop stamps the evaluated symbol.
2. **Wall-clock decision time**: the `PaperBroker` stamps `closed_at` with
   wall-clock `now()`; replay EXIT records landed outside the replay window so
   bucket attribution showed zero trades. Fix: the decision log records the
   market tick time the loop was driven with.

## Out of scope
Live production trading; broker-API integration beyond the paper broker.
