# Volatility-Gated Mean-Reversion Filter + Replay Validation

**Phase 9 — Accuracy / PnL.** Depends on the Edge Discovery Lab findings
(`app/research/FINDINGS.md`), the existing `ScoreFilter` seam (#35), the
`PaperTradingValidator` replay harness (#36), and the regime classifier (#31).
Produces no live-loop / broker changes.

## Why this exists

The Edge Discovery Lab surveyed 237,408 meta-labeled signals across the four
strategies and the 53-symbol backfilled universe. Every strategy / regime /
time-of-day / volatility slice is net-negative after costs **except one**:
`mean_reversion` in the `volatile` regime. Characterising that pocket showed the
profitable trades share a single, robust, economically-obvious signature — high
volatility — and that gating on it roughly doubles-to-2.5×'s expectancy while
retaining ~86% of the PnL:

| slice | n | win% | mean net % | ci_low | PF |
|-------|---|------|-----------|--------|----|
| pocket (ungated) | 607 | 21.3% | +0.395 | +0.152 | 1.96 |
| pocket, `atr_pct >= 0.30` | 249 | 28.5% | **+0.813** | **+0.328** | **2.60** |

The gated slice survives outlier removal (mean without top-3 winners +0.545,
bootstrap ci_low +0.185 — the ungated pocket went *negative* here) and holds in
recent data (recent-window mean +0.926), across 32 of 51 symbols.

This is the first real edge the project has found. This spec turns that offline
finding into a runnable, validated filter: it proves — through the same realistic
replay harness that caught two real bugs in #36 — that trading `mean_reversion`
**only** in the volatile / high-ATR pocket yields net-positive PnL, where the
ungated strategy loses.

## Goal

A `ScoreFilter` that admits a signal only inside the proven pocket, wired into the
`PaperTradingValidator` so a single replay run reports **live-gated PnL vs
backtest-ungated PnL** net of the Indian cost model. Success = gated PnL is
net-positive and beats ungated.

## Non-goals

- No live regime provider (current-day VIX+NIFTY classification). The validation
  uses a precomputed regime calendar over backfilled data.
- No broker / scheduler / real-execution wiring. `#37` (real Dhan execution) and
  `#38` (approval/capital controls) stay deferred until this replay confirms
  positive net PnL.
- No ML model. The selector is a single feature (`atr_pct`); an ML meta-label
  filter on 607 rows would overfit. A rule gate is deliberately the architecture.

## Components

### `VolatilityRegimeFilter` — the gate

In `app/engine/live/score_filter.py`, beside `PassThroughScoreFilter`, so it drops
into the existing `ScoreFilter` seam with no orchestration changes.

Constructor:
- `regime_calendar`: a `date -> MarketRegime` lookup (a `pd.Series` indexed by
  date, as produced by `build_regime_calendar`).
- `min_atr_pct: float = 0.30` — the deployable absolute threshold.
- `strategy_id: str = "mean_reversion"` — only the pocket's strategy is admitted.
- `require_regime: MarketRegime = MarketRegime.VOLATILE`.

`evaluate(signal, candles) -> ScoreResult`:
1. Resolve the signal date: `signal.timestamp` if set, else the last candle's
   `timestamp`; take `.date()`.
2. Reject if `signal.strategy_id != strategy_id` → reason `"not target strategy"`.
3. Reject if `regime_calendar.get(date) != require_regime` → reason
   `"regime not volatile"` (a missing/unclassified date is treated as not
   volatile → rejected).
4. Compute `atr_pct = ATRIndicator(period=14).compute(candles).iloc[-1] /
   candles["close"].iloc[-1] * 100`, matching `app/features/volatility.py` exactly
   so the runtime value equals the `atr_pct` the 0.30 threshold was measured on.
   Reject if `atr_pct < min_atr_pct` → reason `"atr_pct below floor"`.
5. Otherwise accept with `score = atr_pct`.

Guard for degenerate input: if `candles` has too few bars for ATR(14) (ATR is
NaN), reject with reason `"insufficient candles for atr"` rather than raising.

### Wiring `PaperTradingValidator`

Add an optional `score_filter: ScoreFilter | None = None` parameter to
`PaperTradingValidator.__init__`; pass it into the `ExecutionLoop` it constructs
(the loop already accepts `score_filter` and defaults to `PassThroughScoreFilter`).
No other change — the backtest path in `_run_backtests` does **not** use the
filter, so a single run already contrasts gated (live) vs ungated (backtest).

### `scripts/validate_gated_mean_reversion.py`

Mirrors `scripts/paper_trading_validation.py` and `scripts/edge_discovery.py`:
1. Load backfilled candles for `--symbols/--start/--end`.
2. Build the NIFTY/VIX regime calendar (reuse the `edge_discovery.py` loaders).
3. Construct `VolatilityRegimeFilter(regime_calendar, min_atr_pct=--min-atr-pct)`.
4. Run `PaperTradingValidator` on `mean_reversion` with `score_filter=` the gate.
5. Print the headline: **live-gated PnL vs backtest-ungated PnL**, trade counts,
   win rates, and the per-condition buckets already produced by the validator.

The #36 pass/fail *criteria* are not the target here (the filter intentionally
makes live diverge from backtest); the script reports the PnL comparison and the
operator reads it directly.

## Data flow

```
candles (DB) ─┐
              ├─> PaperTradingValidator(strategy=mean_reversion,
regime calendar┘        score_filter=VolatilityRegimeFilter)
              ──> ExecutionLoop replay (gate blocks non-pocket signals)
              ──> LiveBacktestComparison: live(gated) vs backtest(ungated) PnL
              ──> script prints comparison + condition buckets
```

## Testing

TDD, unit tests for `VolatilityRegimeFilter`:
- accepts a `mean_reversion` signal when regime is volatile and `atr_pct >= 0.30`;
- rejects when regime is not volatile (and when the date is absent from the
  calendar);
- rejects when `atr_pct < 0.30`;
- rejects a non-`mean_reversion` signal;
- resolves the date from `signal.timestamp`, and falls back to the last candle
  when `timestamp` is `None`;
- rejects with a clear reason when candles are too few for ATR(14);
- each rejection carries its distinct reason string.

Plus one **real-DB smoke run** of the script over a candle slice (the #36 lesson:
synthetic stubs hid real bugs) as the acceptance test — confirming the pipeline
runs end-to-end and that gated live PnL is net-positive and beats ungated.

## Risks

- **The gate does not reproduce the offline edge in replay.** Possible if the
  replay's fill/exit timing differs from the backtest the pocket was measured on.
  That is exactly what the smoke run surfaces; if so, reconcile the replay path
  before trusting the number — do not proceed to live.
- **Regime look-ahead.** `build_regime_calendar` keys regime on each day from
  *trailing* NIFTY trend + that day's VIX; the filter looks up the signal's own
  date. This uses only information available by the signal's day, consistent with
  how the pocket was measured. No forward leakage.
- **Thin, episodic edge.** The pocket's PnL is concentrated in high-volatility
  quarters. The replay confirms the mechanism works; it is not a promise of
  smooth returns. Position sizing / capital controls (#38) remain deferred.
