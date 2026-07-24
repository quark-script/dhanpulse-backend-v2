# Swing Edge Discovery — Design

**Date:** 2026-07-23
**Status:** Approved
**Context:** The Edge Discovery Lab's full-history verdict on the intraday
catalog was NONE (see `app/research/FINDINGS.md`, PR #49): every strategy's
gross expectancy is a coin flip and the ~0.085% intraday cost floor sinks it.
Per the lab's pre-registered rule, we pivot. The chosen direction is
**swing/positional horizon**: multi-day holds amortize costs over 1–5% moves
instead of 0.1–0.3% intraday moves.

## Decisions (made with user, 2026-07-23)

1. **Long-only, cash delivery.** Overnight shorting is not possible in the
   Indian cash segment; futures shorts need lot-sized capital and expiry
   management. We hunt long edges only.
2. **Universe: NIFTY 200.** ~200 liquid large+mid caps. Enough breadth for
   cross-sectional ranking; still realistically fillable. One-time daily-candle
   backfill via the existing Dhan daily endpoint (reaches ~2014).
3. **First catalog: 3 families** — cross-sectional momentum, uptrend pullback,
   52-week-high breakout (details below).

## Goal and pre-registered decision rule

Measure net-of-cost expectancy of the swing catalog over ~10 years of daily
data BEFORE writing any live/execution code. Reuse of the Edge Discovery Lab's
statistics is deliberate: same bootstrap CIs, same full-vs-recent decay split,
same ROBUST/FRAGILE/DEAD flagging.

**Rule (registered now, before any results):**

- **ROBUST** slice — `ci_low > +0.15%` per trade net of delivery costs, in
  BOTH the full history and the recent split — → proceed to paper validation
  through the existing #36 replay harness (adapted to daily bars). Nothing
  goes live before that.
- **FRAGILE or NONE** → kill or iterate on strategy parameters at most once
  (one pre-declared variant per family, to avoid p-hacking); if still nothing,
  this catalog is dead too and we reassess direction.

**Why the bar is +0.15% and not 0:** the universe is TODAY'S NIFTY 200
constituents. Indices delete losers, so backtesting today's members inflates
long-side results (survivorship bias). We cannot cheaply obtain historical
membership, so instead we demand a margin well above zero and treat marginal
positives as suspect. This caveat must appear in FINDINGS.md next to any
positive result.

## Architecture

### Data layer

- **Universe master:** NIFTY 200 symbol list mapped to Dhan security IDs via
  Dhan's instrument master CSV. New symbols added to the existing `stocks`
  table (no schema change).
- **Backfill:** `scripts/backfill_daily_universe.py` — daily candles
  (`interval_minutes=1440`, the convention already used for NIFTY/VIX daily
  rows) for all ~200 symbols, 2014-01-01 → now, using the existing
  `DhanProvider.fetch_daily_range` + `CandleRepository.bulk_upsert`
  (idempotent `ON CONFLICT DO NOTHING`). Also extend the NIFTY + INDIA VIX
  daily backfill back to 2014 so the regime calendar covers the full span.
- **Scale:** ~200 symbols × ~2,900 trading days ≈ 580k rows. Runs locally in
  minutes. No cloud compute needed.

### Delivery cost model

New `delivery_cost()` in `app/labels/cost_model.py`, parallel to the existing
intraday function. Dhan CNC equity delivery on NSE:

- Brokerage: ₹0 (Dhan delivery is free)
- STT: 0.1% on buy turnover AND 0.1% on sell turnover
- NSE transaction charge: 0.00297% each side
- SEBI fee: 0.0001% each side
- Stamp duty: 0.015% on buy
- DP charge: ~₹15.34 + GST per ISIN per sell day
- GST: 18% on (brokerage + transaction charges + SEBI fee + DP)

Round trip ≈ **0.25–0.30%** for typical position sizes (DP charge makes small
positions relatively more expensive — the model takes trade value as input and
computes the exact figure). Every swing label uses this, never the intraday
model. TDD against a hand-computed fixture.

### Strategy layer — `app/strategies/swing/`

Daily-bar semantics, same Protocol style as the intraday catalog. Two shapes:

- **Per-symbol strategies** (pullback, breakout): consume one symbol's daily
  frame, emit entry/exit signals.
  - **pullback:** close > 200-DMA (uptrend filter) AND RSI(2) < 10 (sharp
    short-term dip) → enter. Exit when close > 5-DMA, or 10-trading-day time
    stop.
  - **breakout_52w:** close breaks the prior 250-day high AND volume >
    1.5× its 20-day average → enter. Exit on trailing stop (close below
    2×ATR(14) from the highest close since entry), or 40-day time stop.
- **Cross-sectional strategy** (momentum_rank): consumes the WHOLE universe's
  daily frames at once — a new shape.
  - Every Friday close (or last trading day of the week): rank universe by
    126-trading-day return, skipping the most recent 5 days (standard
    short-term-reversal skip). Buy the top 20 not already held; hold while a
    name stays in the top 40; sell when it drops out. Positions therefore
    persist across rebalances.

Parameter variants are pre-declared here (the one allowed iteration per
family, per the decision rule): pullback → RSI(3) < 15; breakout → 100-day
high; momentum → 63-day lookback / top 10.

### Daily simulator — `app/research/swing_sim.py`

Event logic is far simpler than the intraday tick simulator, so this is a
small vectorizable module, not a reuse of `app/backtesting/`:

- Signal computed on day *t*'s completed close → entry at day *t+1*'s OPEN.
  No same-bar entries, ever — this is the main look-ahead cheat in swing
  backtests.
- Exits likewise evaluated on close, executed next open — EXCEPT hard stops:
  if day *t+1* opens through a stop level, fill at the actual open (gap
  slippage is real, the stop price is not attainable).
- Net return per trade = gross move minus `delivery_cost()` for that trade's
  value. Since position sizing is out of scope, the simulator assumes a
  nominal ₹50,000 per position when converting flat charges (DP) into
  percentage terms; this assumption is recorded in the output metadata.
- Output: the same signal-outcome table shape the lab already consumes
  (`net_return_pct`, `strategy_id`, `direction`, timestamps, enrichment
  columns).

### Lab integration

- `app/research/expectancy.py` and `app/research/edge_report.py` are
  horizon-agnostic — **reused unchanged**.
- `app/research/signal_outcomes.py` enrichment reused where possible (regime
  via the daily-candle regime calendar, vol terciles); `tod_bucket` is
  meaningless for daily bars and is replaced by a `holding_days` bucket.
- New CLI `scripts/swing_edge_discovery.py`: backfill check → simulate all
  three families → enrich → `build_edge_report` → print + append verdict to
  FINDINGS.md. Slices: strategy, regime, vol_tercile, holding-bucket, year,
  and strategy×regime.

### Testing and process

- Strict TDD (RED before GREEN) for cost model, each strategy's signal rules,
  and the simulator's no-look-ahead/gap-fill behavior.
- **Real-data smoke check before the full run:** pick 2–3 symbols, generate
  signals, hand-verify a handful against actual candle values (the
  cumulative-VWAP lesson: unit tests on synthetic data cannot catch a
  semantically wrong indicator that is internally consistent).
- Frame-length insensitivity check on every indicator the strategies use
  (computing on 10 years vs the last 1 year must give identical signals for
  the overlapping period, up to warm-up windows).

## Out of scope (until an edge is proven)

Live execution wiring, ML meta-label filters, F&O instruments, earnings/event
data sources, position sizing beyond equal-weight, portfolio-level risk
overlays. #37/#38 remain deferred.

## Issue breakdown (dependency order)

1. Delivery cost model (`delivery_cost()` + tests) — foundation, no deps.
2. NIFTY 200 universe backfill (instrument mapping + script + run).
3. Swing strategy families + daily simulator (TDD; depends on 1).
4. Lab run + FINDINGS verdict (depends on 1–3; includes smoke check gate).
