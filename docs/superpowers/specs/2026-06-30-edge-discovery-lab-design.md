# Edge Discovery Lab

**Phase 9 — Accuracy / PnL.** Research milestone. Depends on existing
`SignalDatasetBuilder` (#26-#29), the regime classifier (#31), and the cost
model. Produces no live-loop changes.

## Why this exists (the diagnosis)

Measured facts from the current system, not assumptions:

1. **ORB has ~zero raw edge.** It trades 2:1 reward:risk; breakeven win rate at
   2:1 is 33.3%. Realised signal win rate (label base rate) is ~32.7%. Gross
   expectancy ≈ 0; the ~0.07% round-trip cost tips it net-negative. This is why
   backtest PnL is −1739 and live paper PnL is −603 over the #36 window.
2. **The meta-label ML filter is correctly built but weak.**
   `SignalDatasetBuilder` already labels each signal by its *actual* net-of-cost
   trade outcome (López de Prado meta-labeling). The trained LightGBM gets
   **mean AUC 0.55**, top-decile precision **0.394 vs 0.327 base** — a real but
   small lift.
3. **The edge is non-stationary.** Walk-forward folds 1-13 hold AUC ~0.56-0.62;
   the most recent folds (16-18) collapse to AUC 0.49-0.51 with top-decile
   precision *below* base rate. Whatever edge existed in older data is gone or
   negative in recent data.

Conclusion: wiring the current filter live (the deferred half of #29) would ship
a filter that does not work on current markets. Before building any more
execution infrastructure, we must answer one question with data:

> **Is there any slice — ML-score × regime × time-of-day × symbol-volatility ×
> strategy — where net-of-cost expectancy is reliably positive, and does it
> survive in recent data?**

We have every input needed to answer this and have never run the analysis. The
Edge Discovery Lab is that analysis.

## Goal

A pure offline research harness that maps where net-of-cost expectancy is
positive (if anywhere) across the strategy catalog and the candle universe, with
confidence intervals and an explicit old-vs-recent split so decay is visible.
Its output decides the next project — it does not itself trade.

## Non-goals

- No `ExecutionLoop` / live-loop changes.
- No model retraining or new features (that is a *possible* downstream project,
  only if the lab shows current features have capped out).
- No #38 (approval/capital controls) or #37 (real Dhan execution). Those remain
  deferred until a robust positive pocket is proven.

## Universe decision

Run first over the 56 backfilled symbols (50 NIFTY + LTIM + 3 indices,
2024-04-22 → 2026-04-20). The lab is **universe-agnostic**: symbol-volatility
tercile is a first-class slicing dimension, so the "large-caps are too efficient"
hypothesis is directly testable. If the lab shows edge concentrated in the
high-volatility tercile, the user backfills a volatile mid-cap basket and we
re-run the same harness unchanged.

## Approach

Survey **all four strategies** in the catalog (`orb`, `mean_reversion`,
`trend_following`, `indicator_blend`), not just ORB — more shots at finding edge,
and it reveals which strategy works in which regime. Reuse the existing
meta-labeled signal table; add expectancy analysis and slicing on top.

## Components

### `app/research/signal_outcomes.py` — assemble the raw table

Thin orchestration over `SignalDatasetBuilder.build_from_multiple`. For a given
strategy catalog + candle universe, produces one DataFrame: one row per signal
with `timestamp, symbol, strategy_id, direction, entry_price, net_return_pct,
label` plus the feature snapshot. Then **enriches** each row with the slicing
keys the analyzer needs:

- `regime`: from `build_regime_calendar` (#31) keyed on entry date. Requires
  NIFTY + VIX daily closes (already in the DB as index symbols).
- `tod_bucket`: time-of-day band from entry timestamp — `open_drive`
  (09:15-10:00), `morning` (10:00-12:00), `midday` (12:00-13:30),
  `power_hour` (13:30-15:15).
- `vol_tercile`: per-symbol ATR%-of-price tercile (`low`/`mid`/`high`) computed
  over the window, so symbols are ranked by their own realised volatility.
- `ml_score`: optional. If a trained model + feature columns are supplied, attach
  its predicted probability per row so score-quantile slicing works. If absent,
  score-quantile slices are skipped (the lab still runs on the other dimensions).

This module does the joins/enrichment only; no statistics.

### `app/research/expectancy.py` — the core, pure and TDD'd

Pure functions over the enriched table. No I/O, no DB.

- `ExpectancyStats` dataclass: `n_trades, win_rate, mean_net_return_pct,
  expectancy_r, total_net_pnl_pct, ci_low, ci_high` where `expectancy_r` is mean
  net return expressed in units of average risk (R), and `ci_low/ci_high` are a
  **bootstrap confidence interval** on mean net return (so single lucky trades do
  not create phantom pockets).
- `compute_expectancy(rows) -> ExpectancyStats`: the aggregate for any subset.
- `slice_expectancy(rows, by) -> dict[key, ExpectancyStats]`: group by one or
  more dimensions (`ml_score_quantile`, `regime`, `tod_bucket`, `vol_tercile`,
  `strategy_id`, `direction`) and compute stats per group. Score-quantile uses
  configurable `n_quantiles` (default deciles).
- All math is unit-tested against hand-computed fixtures — correctness of the
  measurement is the whole point; a buggy lab gives false confidence.

### `app/research/edge_report.py` — rank and decide

- `build_edge_report(rows, *, recent_split_date, dimensions, config)`:
  1. computes `slice_expectancy` over the requested dimension combinations,
  2. repeats the computation on the **recent** partition (rows on/after
     `recent_split_date`) so each pocket has a full-window stat *and* a
     recent-window stat,
  3. ranks slices by lower-CI-bound expectancy,
  4. flags a slice **ROBUST** when full-window `ci_low > cost-aware floor` AND
     recent-window expectancy is also positive (survives decay), **FRAGILE**
     when positive on the full window but not recent, **DEAD** otherwise.
- `EdgeReport` carries the ranked slices + the headline verdict
  (`ROBUST_POCKET_FOUND` / `ONLY_FRAGILE` / `NONE`).

### `scripts/edge_discovery.py` — CLI runner

Mirrors `scripts/paper_trading_validation.py`: loads candles from the backfilled
DB for `--symbols/--start/--end`, builds the catalog, optionally loads a trained
model for score slicing (`--model-run <mlflow_run_id>`), runs the report, and
prints a ranked table + verdict. `--recent-split YYYY-MM-DD` controls the
old/recent boundary (default: last 20% of the window by date).

## Data flow

```
candles (DB)  ──> SignalDatasetBuilder (existing, meta-labeled outcomes)
              ──> signal_outcomes.enrich  (+regime +tod +vol_tercile +ml_score)
              ──> expectancy.slice_expectancy  (per-slice stats + bootstrap CI)
              ──> edge_report.build_edge_report (full vs recent, rank, flag)
              ──> CLI prints ranked pockets + verdict
```

## Decision rule (what the output triggers)

- **ROBUST_POCKET_FOUND** → next project: wire exactly that slice (score
  threshold + regime/tod/vol gate) into the live `ScoreFilter`/loop and
  re-validate via the #36 harness. This is the path to positive PnL.
- **ONLY_FRAGILE / edge only in high-vol tercile** → user backfills a volatile
  mid-cap basket; re-run the unchanged lab on the wider universe.
- **NONE** → the edge is not in the current strategies/features. Pivot to new
  strategies or richer features (microstructure/cross-sectional), having proven
  it cheaply instead of shipping a loser.

## Testing

- `expectancy.py`: unit tests on hand-computed fixtures — win rate, mean net
  return, expectancy-in-R, bootstrap CI determinism (seeded), slicing
  correctness, empty/degenerate inputs.
- `signal_outcomes.py`: enrichment tests — regime/tod/vol_tercile/ml_score keys
  attach correctly; behaviour when model/VIX data is absent (graceful skip).
- `edge_report.py`: ROBUST/FRAGILE/DEAD flagging against constructed slices;
  recent-split partitioning; verdict selection.
- One end-to-end smoke run over a small real-DB slice (the #36 lesson: synthetic
  stubs hid two real bugs; always run the real harness).

## Risks

- **The lab finds no edge.** That is a valid, valuable outcome — it redirects
  effort away from execution plumbing toward signal research, with evidence.
- **Bootstrap noise on thin slices.** Mitigated by a minimum-trade-count gate
  per slice (slices below `min_trades` are reported but never flagged ROBUST).
- **Look-ahead in enrichment.** `vol_tercile` is an explicitly research-only
  *symbol-level* attribute (a symbol's volatility rank over the whole window),
  used to attribute where edge lives — never as a live/tradable feature — so
  full-window computation is acceptable. `regime` and `tod_bucket`, by contrast,
  are per-signal keys that must use only information available at/before the
  signal; tests assert no forward leakage for those two.
