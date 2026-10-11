# Edge Discovery Lab — Findings (Run 1)

**Date:** 2026-07-04 · **Issue:** #48 · **Milestone:** #12 (Edge Discovery & Accuracy)

## What was run

The full lab (`scripts/edge_discovery.py`) over:

- **Universe:** 20 NIFTY symbols (ADANIENT, ADANIPORTS, APOLLOHOSP, ASIANPAINT,
  AXISBANK, BAJAJ-AUTO, BAJAJFINSV, BAJFINANCE, BEL, BHARTIARTL, BPCL, BRITANNIA,
  CIPLA, COALINDIA, DIVISLAB, DRREDDY, EICHERMOT, ETERNAL, GRASIM, HCLTECH)
- **Window:** 2024-04-22 → 2026-04-20 (5-min candles), recent split at last 20%.
- **Strategies:** all four (`orb`, `mean_reversion`, `trend_following`,
  `indicator_blend`).
- **Signals:** **91,760** meta-labeled trades, net of the Indian cost model.
- **Dimensions:** strategy, regime, time-of-day, volatility tercile, direction,
  plus strategy×{regime, tod, vol} combos — 8 groupings.

## Headline

**Verdict: `ROBUST_POCKET_FOUND`.** Exactly one slice out of ~40 clears the bar
(full-window bootstrap lower-CI > 0 **and** recent-window expectancy > 0, on
≥30 trades):

| slice | n | win% | mean net % | ci_low | recent % | flag |
|-------|---|------|-----------|--------|----------|------|
| **mean_reversion / volatile** | 231 | 21.2% | **+0.354** | **+0.060** | **+0.372** | ROBUST |

Everything else — every strategy on its own, every regime, every time-of-day,
every volatility tercile, both directions — is **net-negative after costs** and
flagged DEAD. A handful of slices (e.g. `mean_reversion/power_hour`) are FRAGILE
(positive full-window mean but not robust / decayed).

This is the single most important result of the whole accuracy effort: **the raw
strategy catalog has no broad edge; the only durable, cost-surviving pocket is
mean reversion in the volatile regime.**

## Why this pocket is plausible (not just noise)

- **Economically coherent.** Mean reversion — fading stretched moves — is exactly
  the behaviour that *should* pay in high-volatility / choppy regimes and bleed
  in trending ones. The lab found the a-priori-correct combination, not a random
  one.
- **Survives decay.** Recent-window expectancy (+0.372) is *stronger* than the
  full window (+0.354). The edge is not a stale-data artifact — the failure mode
  that killed the old ML filter (#29 diagnosis) does not appear here.
- **Low-win / high-payoff shape.** 21.2% win rate with +0.354% mean net implies
  winners ~4× the size of losers — the classic asymmetric mean-reversion payoff
  (occasional large snapbacks fund many small stop-outs).

## Why it must be verified before wiring live

- **Thin, fat-tailed sample.** n=231 over two years. A 21% win rate means the
  mean is carried by a small number of large winners; a percentile bootstrap can
  be optimistic on heavy-tailed data. Need to confirm the +0.354 is **not driven
  by 2–3 outlier trades**.
- **Multiple comparisons.** ~40 slices were tested at a 95% CI; ~1 false positive
  is expected by chance alone. One robust slice is right at that noise floor —
  economic coherence is what tips it toward real, but it is not proof.
- **Universe is 20 large-caps.** The pocket must **generalize** to held-out
  symbols before any capital rides on it.

## Decision (per the spec's decision rule)

`ROBUST_POCKET_FOUND` → the path to positive PnL is to **gate `mean_reversion`
to fire only in the volatile regime** and validate it. But given the caveats
above, the immediate next task is **verification/hardening, not live wiring**:

1. **Interrogate the pocket** — distribution of the 231 net returns, per-symbol
   and per-month concentration, trimmed mean, and profit-factor with the top
   winners removed. Kills or confirms the fat-tail worry. *(cheap, offline)*
2. **Out-of-sample generalization** — re-run the lab on a *disjoint* symbol
   basket (and, if it holds, the full 56-symbol universe). The pocket must
   reappear on symbols it was not discovered on.
3. **Only if it survives 1–2:** build a regime-gated mean-reversion config and
   re-validate PnL through the #36 replay harness. `#37`/`#38` (real execution,
   capital controls) stay deferred until this passes.

If interrogation shows the pocket is outlier-driven or fails out-of-sample, it
reverts to FRAGILE in practice and the branch changes to "widen the universe /
richer features" — proven cheaply, exactly as the lab was built to do.

## Interrogation of the pocket (step 1) — outlier-driven

Ran the 231 `mean_reversion/volatile` trades through a concentration/fat-tail
check (`interrogate.py` on the dumped table):

| check | value | reading |
|-------|-------|---------|
| median net % | **−0.44** | the *typical* trade loses; the mean is all tail |
| top-3 winners share | **66%** of total PnL | 3 of 231 trades carry it |
| mean without top-3 | +0.354 → **+0.12** | edge mostly evaporates |
| 10% trimmed mean | **−0.28** | trim the extremes → net negative |
| bootstrap ci_low w/o top-3 | +0.048 → **−0.095** | ROBUST flag hinged on ~3 trades |
| ADANIENT (1 symbol) | 29% of PnL, 7 trades | single-name concentration |
| by quarter | 2025Q2 + 2026Q2 ≈ 85% | two quarters carry it |

**Conclusion: the flag is technically correct but economically fragile.** The
percentile bootstrap + min-trades gate did not guard against a heavy right tail
resting on ~3 observations (large snapbacks, e.g. a +26% single trade). Naively
gating `mean_reversion`→volatile and wiring it live would trade the median
−0.44% loser and bleed between rare wins. **That path is ruled out.**

But this is the *only* slice in the survey with a real **positive tail to
harvest** — every other slice is symmetrically negative. Large mean-reversion
snapbacks in the volatile regime are real and big, just rare (21% win, ~5 events)
and, on 20 large-caps, too concentrated and too thin (231 signals) to trust or to
train a selective filter on.

## Revised decision

The problem (concentration + thinness) has one cheap fix: **the run used only 20
of the 53 tradable symbols already backfilled.** Next task:

1. **Full-universe re-run (53 symbols, free).** Re-run the lab + re-interrogate.
   Does the tail *de-concentrate* across many symbols/quarters (real, harvestable
   edge with enough data for a filter) or stay in one name / two quarters
   (artifact)?
2. If de-concentrated and still positive → **build a selective meta-label filter
   scoped to `mean_reversion/volatile`** — separate the big-snapback setups from
   the 79% that stop out. This is the accuracy win, and this pocket is the first
   place a secondary filter has a positive tail to bite on.
3. If still concentrated/thin → user backfills **volatile mid-caps** (where
   snapbacks are larger/more frequent) and re-run.

`#37`/`#38` remain deferred until a *de-concentrated, filterable* pocket exists.

## Full-universe re-run (step 1 done) + the selectivity rule (BREAKTHROUGH)

Re-ran on all **53 tradable symbols** (237,408 signals). Verdict again
`ROBUST_POCKET_FOUND`, same pocket, now **n=607**. The tail **de-concentrated**:

| metric | 20-sym | 53-sym |
|--------|--------|--------|
| top-3 winners' share | 66% | 39% |
| mean without top-3 | +0.12 | +0.24 |
| bootstrap ci_low without top-3 | −0.095 | **+0.067** |
| contributing symbols | ~13 | ~31 |

The edge is no longer 3 trades — with the full universe it is a real
distributional property.

**Then the key result.** Characterising winners vs losers *inside* the pocket
(univariate AUC on the feature snapshots) showed the big winners (>1% net) share
one coherent signature: **high volatility** (`atr_pct`, `bb_width`,
`realized_vol_20` all AUC ≈ 0.63) plus stretch/oversold (`vwap_dist_pct`,
`return_5`, `macd_hist`). Testing these as *gates* (not just rankers):

- **Stretch gates do nothing** — good univariate AUC, useless as a filter
  (mean ≈ 0). A red herring.
- **The volatility gate roughly doubles-to-2.5×'s expectancy** and keeps most of
  the PnL:

| gate | n | win% | mean net % | ci_low | PF | PnL kept |
|------|---|------|-----------|--------|----|---------|
| baseline pocket | 607 | 21.3% | +0.395 | +0.152 | 1.96 | 100% |
| `atr_pct` top-tercile | 207 | 30.0% | **+0.994** | **+0.402** | **2.89** | 86% |
| `atr_pct` ≥ 0.30 (absolute, deployable) | 249 | 28.5% | +0.813 | +0.328 | 2.60 | 89% |

The gated slice **survives outlier removal** (mean without top-3 = +0.545, ci_low
without top-3 = **+0.185** — the ungated pocket went *negative* here) and **holds
in recent data** (recent-window n=122, mean **+0.926**, no decay), across 32 of
51 symbols. It stays episodic by quarter (2025Q2 large, 2024Q2 negative even when
gated) — inherent to a volatility-event strategy, not a defect.

### The rule (evidence-backed, deployable)

> Admit a `mean_reversion` signal **only when** `regime == volatile` **and**
> `atr_pct >= 0.30`. This turns a net-negative strategy catalog into a slice with
> **mean +0.81%/trade, PF 2.60, robust lower CI bound +0.33** — the first real
> edge in the project.

Note the selector is a **single, robust, economically-obvious feature**
(volatility magnitude), **not** a 59-feature ML model — so a simple gate is the
right architecture; an ML meta-label filter on 607 rows would overfit. The earlier
plan to "train a selective meta-label filter" is **superseded** by this simpler,
more robust finding.

### Next task (the build)

Wire this gate as a `mean_reversion` config / `ScoreFilter` (`regime==volatile &
atr_pct>=0.30`) and re-validate PnL through the #36 replay harness. Live regime
needs the current-day classification (VIX + NIFTY trend); `atr_pct` is already a
computed feature at signal time. `#37`/`#38` still deferred until the #36 replay
confirms positive net PnL on the gated strategy.

---

## 2026-07-05 — #36 replay of the gated pocket: mechanics validated, sample underpowered

The gate was built (`VolatilityRegimeFilter` in `app/engine/live/score_filter.py`,
wired via the optional `score_filter` seam in `PaperTradingValidator`) and run
through the tick-by-tick replay harness (`scripts/validate_gated_mean_reversion.py`).

Largest tractable replay — 10 symbols x 2 years (2024-04-22 → 2026-04-20):

| path | trades | PnL | win rate |
|---|---|---|---|
| GATED (live loop + filter) | 9 | −29 | 55.6% |
| UNGATED (backtest) | 1412 | +1,475 | 12.6% |

**Interpretation:**

- The replay proves the *plumbing*: signals flow through the live loop, the
  filter fires, only volatile-regime + high-ATR mean-reversion trades pass, and
  self-managed exits close them. Two real bugs were caught and fixed this way
  (UTC-vs-IST bucketing; DatetimeIndex date resolution) — synthetic tests would
  have missed both.
- It does **not** re-measure the edge: 9 trades is noise (offline pocket is
  n=249 across 53 symbols / 2 yr; a 10-symbol replay cannot muster the events —
  tick-by-tick replay of the full universe is computationally intractable at
  ~2M ticks per 7 symbol-years). The −29 PnL on 9 trades is within noise of zero;
  the ungated +1,475 on this symbol subset is itself unrepresentative (the same
  strategy is net-negative universe-wide).
- **Verdict for #48 acceptance:** offline edge = proven (bootstrap CI, outlier
  robustness, recency hold). Execution mechanics = proven. Replay-scale PnL
  confirmation = *underpowered pending more data*. The binding constraint is
  volatility EVENTS, not bars — the pocket is concentrated in episodic
  volatile-regime windows, and the current 2024-2026 backfill contains few.

### Unblocking data expansion

The Dhan intraday history probe (how far back `/charts/intraday` serves 5-min
candles) is blocked: `DHAN_ACCESS_TOKEN` expired 2026-04-22 (Dhan tokens are
~24 h JWTs; DB backfill also stops 2026-04-20 for the same reason). Once
refreshed, the plan is: probe retention depth, then backfill 2018-2024
(captures the 2020 COVID crash and 2022 selloff — exactly the volatile-regime
events the pocket trades) and re-run both the edge report and the gated replay
at full power.

---

## 2026-07-13 — CRITICAL: cumulative-VWAP bug invalidates all prior lab results

Extending history to 2017 (9.09M candles) exposed a measurement bug that
invalidates every finding above, including the "pocket."

**The discovery chain:** the full-history edge report returned ONLY_FRAGILE
(pocket over 2017-2026: mean +0.113, ci_low −0.040). Cross-checking the
original 2024-2026 window against the old run showed the same window, same
volatile days, but *different signals*: 7,991 vs 3,903 mean_reversion signals,
win rate 21% vs 4%, and even signals with identical (symbol, timestamp,
direction) had different net returns (mean |Δ| 0.43%).

**Root cause:** `VWAPIndicator` accumulated over the ENTIRE input frame — no
daily session reset. The backtest engine precomputes indicators once over the
full frame, so "VWAP" in a 2-year run was a 2-year volume-weighted average and
in a 9-year run a 9-year average. mean_reversion's entry gate (VWAP distance)
and target (VWAP reversion) were therefore garbage in every backtest, and the
2024-2026 "edge" (+0.81%/trade gated) was substantially an artifact: "revert
to the multi-year average" produced absurd targets that happened to harvest
crash-rebound tails in that particular window.

**Fix (commit db1e991, TDD):** session-anchored VWAP — cumsums reset per IST
calendar day (timestamp column or DatetimeIndex, tz-aware → IST). Verified:
signals are now frame-start-insensitive (synthetic two-frame test: 21/21
identical signals, max return diff 0.000000).

**Status:** every number above this section was measured with broken VWAP.
The full-history edge report must be re-run with the fix before ANY
conclusion about mean_reversion (or indicator_blend, which also consumes
VWAP) is drawn. ORB and trend_following do not gate on VWAP, so their DEAD
verdicts likely stand, but will be re-measured anyway.

**Lesson (again, compounding #36's):** real-data smoke runs catch what
synthetic tests cannot — but only if the harness itself is validated for
*consistency across contexts*. A same-window/different-frame invariance check
now exists as a cheap guard and should accompany any future indicator work.

---

## 2026-07-13 — TRUE VERDICT (fixed VWAP, 9.3 years, 53 symbols): NONE

Re-run of the full edge report with session-anchored VWAP (db1e991) over
2017-04 → 2026-07: **1,272,081 signals**, 8 dimensions, bootstrap CIs.

**Every slice in every dimension is DEAD.** Best slice
(mean_reversion/low-vol-tercile): mean −0.065%, ci_high < 0. The former
"pocket" (mean_reversion/volatile, atr_pct ≥ 0.30) is now *consistently*
negative in every single year including 2020: n=7,958, mean −0.112%,
ci=[−0.130, −0.093], PF 0.73. The old +0.81%/trade edge was entirely the
cumulative-VWAP artifact.

**Why, precisely — gross vs net per strategy (all trades):**

| strategy | mean gross | mean net |
|---|---|---|
| indicator_blend | +0.004% | −0.083% |
| mean_reversion | −0.001% | −0.085% |
| orb | −0.004% | −0.088% |
| trend_following | −0.018% | −0.102% |

Gross expectancy is a coin flip (±0.02% of zero) for the entire catalog;
the ~0.085% round-trip cost then sinks everything. There is nothing for a
filter — rule-based or ML — to select: meta-labeling can only *concentrate*
an edge that exists, and none does. Fixed-VWAP mean_reversion now behaves
sanely (win 43% at ~1:1 payoffs vs the artifact's 9%), it just has no alpha.

### Decision (per the lab's pre-registered rule: NONE → pivot)

The 4-strategy intraday catalog is dead — do NOT deploy live, do NOT spend
further effort filtering it. The binding constraint is structural: at a
5-minute horizon the achievable per-trade alpha of these price-action rules
(≈0.00-0.02% gross) sits an order of magnitude below the Indian cost floor
(≈0.07-0.09%). Candidate pivots, in rough order of expected value:

1. **Longer horizon (swing/positional, days not minutes)** — same cost
   floor amortized over 1-5% moves instead of 0.1% moves. The existing
   lab, cost model, and data (incl. 1440-interval candles) transfer as-is.
2. **Event/overnight structure** (gap dynamics, expiry effects, earnings
   drift) — genuinely different information sources, testable in this lab.
3. **New intraday families only if they carry a structural reason to beat
   0.09%** (e.g. opening auction imbalance) — plain indicator recombinations
   need not apply; this run put a CI on that whole class.

The Edge Discovery Lab did its job: it cost a few compute-days and one
₹499 subscription to prove — before any live rupee was risked — that the
current system would have lost ~0.09% per trade, forever.

---

# Swing Edge Discovery — first cost-surviving edge (#52)

**Date:** 2026-07-24 · **Issue:** #52 · **Milestone:** #13 (Swing Edge Discovery)

After the intraday catalog verdict of NONE, we pivoted to a swing/positional
horizon (design: `docs/superpowers/specs/2026-07-23-swing-edge-discovery-design.md`).
Multi-day holds amortize the delivery cost floor (~0.26% round-trip CNC) over
1–5% moves instead of 0.1% intraday moves.

## What was run

- **Universe:** NIFTY 200 (195 symbols with ≥1yr daily history), daily bars.
- **History:** 2014–2026 (541,733 daily 1440-interval candles backfilled from
  Dhan; NIFTY + INDIA VIX daily extended to 2014 for the regime calendar).
- **Catalog (long-only, cash delivery):**
  - `swing_pullback` — close > 200-DMA AND RSI(2) < 10; exit close > 5-DMA or
    10-day time stop.
  - `swing_breakout_52w` — new 250-day closing high on ≥1.5× avg volume;
    exit 2×ATR trailing stop or 40-day time stop.
  - `swing_momentum_rank` — weekly cross-sectional rank by 126-day return
    (skip last 5d); buy top 20, hold while in top 40.
- **Costs:** delivery model (`calculate_delivery_cost`), ₹50k nominal position.
- **Gate:** pre-registered ROBUST bar `ci_low > +0.15%/trade` (the +0.15%
  margin, not 0, covers survivorship bias — see caveat below), full AND recent.
- **18,988 simulated trades.** Simulator enforces t+1-open fills (no same-bar
  look-ahead) and gap-through-stop fills at the actual open. Verified on real
  data: pullback/breakout signals hand-checked against raw candles, and
  frame-length insensitivity confirmed (identical signals on 12yr vs 4yr
  frames — the check the cumulative-VWAP bug would have failed).

## Result: swing_pullback is a real, broad, persistent edge

| strategy | n | win% | gross | net mean | ci_low | recent | median hold |
|---|---|---|---|---|---|---|---|
| **swing_pullback** | 13,887 | 63.9% | +0.62% | **+0.360%** | **+0.287%** | +0.236% | 3 days |
| swing_momentum_rank | 1,141 | 53.0% | — | +15.19% | +10.18% | +2.58% | 52 days |
| swing_breakout_52w | 3,960 | 38.5% | — | +0.588% | +0.220% | −0.477% | 11 days |

**swing_pullback is the headline finding — the first cost-surviving edge in
the project.** Net +0.36%/trade (gross +0.62%, i.e. the ~0.26% delivery cost
is real and paid), and it holds up to every interrogation that killed prior
"edges":

- **Not outlier-driven:** top-3 winners = 1% of total PnL; mean-without-top-3
  = +0.355% ≈ mean. (The intraday pocket died here — it was 66% top-3.)
- **Not concentrated:** 195 symbols traded, top-5 = 15% of PnL.
- **Persistent:** positive net-mean in **12 of 13 years**, including COVID
  2020 (+0.02%) and the 2022 selloff (+0.08%). Only the partial 2026 is
  slightly negative (−0.07%). Best years 2021 (+0.71%), 2023 (+0.63%),
  2024 (+0.54%).
- **Recent-surviving:** recent-window +0.236% > the +0.15% floor.

The economic logic is clean: a short-term oversold dip (RSI(2)<10) inside a
long-term uptrend (>200-DMA) mean-reverts within ~3 days, and a ~0.86% median
move clears the ~0.26% delivery cost with room to spare. This is the same
mean-reversion instinct as the (dead) intraday pocket, but at a horizon where
the move is 10× the cost instead of ~1×.

## momentum_rank: real edge, but magnitude is survivorship-inflated

Momentum's per-trade mean (+15%) is NOT a tradeable expectation. It is
dominated by multi-month holds of names that 10×'d — the top-5 PnL symbols
are ADANIGREEN, ADANIENSOL, PATANJALI, DIXON: exactly the stocks that are in
today's NIFTY 200 *because* they mooned. Honest figures: median per-trade
+0.71% over a 52-day hold ≈ **+5% net annualized median**. There is a real
momentum tilt (win 53% with a fat right tail, positive recent +2.58%), but
its magnitude cannot be trusted without point-in-time (survivorship-free)
index membership. **Do not size on the +15% number.**

## breakout_52w: kill

Median trade −2.06%, win 38.5%, recent NEGATIVE (−0.48%). The positive mean
is a lottery-ticket tail (top-5 symbols = 58% of PnL, all survivorship
winners). This is a moonshot profile, not a cost-surviving edge. Dead.

## Survivorship caveat (applies to all three)

The test universe is today's NIFTY 200 constituents. Indices delete losers,
so any long-only backtest on current members is optimistic — dip-buys on
names that later delisted/collapsed (no bounce) are absent. The +0.15% floor
margin is our guard; pullback clears it (ci_low +0.287) but not enormously.
This is the single biggest reason the next step is validation, not deployment.

## Decision (per the pre-registered rule: ROBUST → advance to validation)

**swing_pullback advances.** It is the first family, intraday or swing, to
clear the survivorship-adjusted floor at the whole-strategy level (not a
cherry-picked slice) while surviving outlier, concentration, and recency
interrogation. Next steps before any capital:

1. **Walk-forward / paper validation** of pullback via the #36 replay harness
   (adapted to daily bars) — confirm out-of-sample and check the 2025→2026
   softening isn't the start of decay.
2. **Survivorship-free universe** — obtain point-in-time NIFTY 200 membership
   (or test on a delisting-inclusive universe) to put an honest floor under
   both pullback and momentum. This is the highest-value data task now.
3. **momentum_rank** kept as a candidate pending (2); breakout_52w dropped.

#37/#38 (live execution) remain deferred until (1) and (2) confirm the edge
holds survivorship-free and out-of-sample. But for the first time the lab has
a GREEN candidate, not a kill.

---

# Swing Validation — pullback edge is real but NOT deployable as-is (#55)

**Date:** 2026-07-24 · **Issue:** #55 · **Milestone:** #14 (Swing Validation)

The +0.36%/trade pullback edge (above) is a per-trade statistic — it ignores
capacity and capital. To answer "would this actually make money?" we ran a
portfolio backtest (`app/research/swing_portfolio.py`): walk all 13,887
pullback trades chronologically under a capital + concurrent-position cap,
equal-weight sizing, one position per symbol, delivery costs already in each
trade's net return.

## Portfolio result (₹10L capital, 2014-10 → 2026-07)

| max positions | CAGR | total return | max drawdown | signals taken | capital utilization |
|---|---|---|---|---|---|
| 5 | 6.6% | +112% | 38.0% | 3,011 (22%) | 22% |
| 10 | 4.2% | +62% | 40.0% | 5,209 (38%) | 38% |
| 15 | 4.6% | +70% | 36.1% | 6,879 (50%) | 50% |
| 20 | 5.1% | +79% | 34.0% | 8,251 (59%) | 59% |
| 30 | 4.3% | +64% | 31.4% | 10,257 (74%) | 74% |

**Benchmark — NIFTY buy-and-hold, same window: CAGR 9.9%, max DD 38.4%.**

## Verdict: real edge, not a deployable standalone strategy

swing_pullback as a long-only portfolio delivers **4–6.6% CAGR with 31–40%
drawdown — worse return than simply holding a NIFTY index fund (9.9%), at
similar risk.** The per-trade edge is genuine and survives every statistical
check, but it does not translate into a deployable money-maker, for two
structural reasons:

1. **Capital inefficiency.** 3-day median holds leave capital idle 26–78% of
   the time. The edge exists per trade but there aren't enough concurrent,
   uncorrelated opportunities to keep capital working. (Idle cash earns 0% in
   this sim; parking it in a ~6% liquid fund would lift the blended return
   toward index parity — but parity-at-similar-drawdown is not a compelling
   standalone product.)
2. **Correlated failure in crashes.** Drawdowns stay at 30–40% because
   pullbacks fail *together* when the whole market turns (2018, 2020, 2022) —
   exactly when all open slots are long.

## What this means

The edge is best understood as a **component, not a strategy**: a genuine
+0.36%/trade selectivity signal that could add value *if* paired with
something that fixes capital efficiency or concentrates it to the best
subset. Candidate directions, in order:

1. **Selectivity (ML meta-label on pullback).** The per-trade edge is broad
   and thin; a filter that lifts it to (say) +0.8–1.0% on the top quintile
   would let a capacity-capped portfolio beat buy-and-hold. This is the
   López de Prado meta-label idea, now on a horizon where the base edge is
   real (unlike the intraday version, which was a VWAP artifact).
2. **Crash overlay** (regime filter to flatten in bear/high-VIX regimes) to
   cut the 30–40% drawdown — the swing lab already shows pullback is
   strongest in volatile/range and weak in bear.
3. **momentum_rank** once survivorship-free data exists (#56/#57) — it had a
   higher per-trade edge and longer holds (better capital efficiency), so its
   portfolio economics may be genuinely better than pullback's.

**Decision:** do NOT deploy pullback standalone. #37/#38 stay closed. The
validation did its job — it caught, before any capital, that a statistically
real edge is not an economically deployable one. Next: build the meta-label
selectivity layer (1) and/or get survivorship-free data for momentum (2).

---

# Strategic reframe — the regime-scaled index core (risk overlay)

**Date:** 2026-07-24 · **Milestone:** #14 (Swing Validation) · exploratory

Validation showed pullback is a real but non-deployable *standalone* edge
(loses to buy-and-hold). Cheap experiments then ruled out patching it:

- **Entry regime-gating** (skip pullback entries in bear regime): lifts CAGR
  4.2%→6.2% but does NOT cut the 40% drawdown — the drawdown comes from
  positions already open when the market turns, not from new entries.
- **Protective stops** (ATR trailing) on pullback: actively HARMFUL — CAGR
  goes negative, DD rises to 55–67%. Stops fight mean-reversion (they exit at
  the maximum dip, right before the intended bounce). Mean-reversion and
  stop-losses are fundamentally incompatible.

**Conclusion: don't try to rescue pullback standalone.** The drawdown is
structural to long-only equity. The lever that works is de-risking the whole
book by regime, tested at the index level:

## Regime-scaled NIFTY vs buy-and-hold (2014–2026, prior-day regime, net of 5bps rebalance cost)

Exposure rule: bull 100%, range 75%, volatile 50%, bear 0% (cash at ~6% liquid).

| | CAGR | max DD | Sharpe |
|---|---|---|---|
| NIFTY buy-and-hold | 11.3% | 38.4% | 0.76 |
| **regime-scaled index** | 9.8% | **20.3%** | **0.98** |

Drawdown nearly halved for ~1.5% CAGR give-up; Sharpe 0.76→0.98. **Robust
across both sub-periods** (Sharpe 0.46→0.70 in choppy 2014–20; 1.15→1.31 in
bull 2020–26 — better risk-adjusted in BOTH, even where it gives up raw
return). ~15×/yr turnover, deployable via NIFTYBEES ETF or NIFTY futures.

Caveat: the graded weights (75%/50%) are lightly hand-tuned; the un-tuned
0/1 ex-bear rule already gives Sharpe 0.88, so the effect isn't an artifact of
the weights. Still needs formal walk-forward before sizing.

## The synthesis (target = best risk-adjusted, per user)

A coherent **core-satellite** design where the pieces reinforce each other:

- **Core = regime-scaled index.** ~10% CAGR at ~20% DD, Sharpe ~1.0. Beats
  buy-and-hold risk-adjusted with zero stock-picking.
- **Satellite = the edges (capped sleeve).** Crucially, the core holds CASH
  precisely in volatile/range regimes — which is exactly when swing_pullback
  (a mean-reversion edge, strongest in volatile) works. The core's de-risked
  cash funds the satellite when the satellite has its edge, fixing the
  capital-inefficiency that killed pullback standalone.
- **momentum_rank** (pending survivorship-free data #56) would be the
  trend-regime satellite — it works when pullback is idle (bull/trending).

Net: the drawdown problem, the capital-efficiency problem, and the
"which edge when" problem all resolve together under one regime-aware
allocation. This is the plan worth building — not a better single predictor.

**Next builds:** (1) productionize the regime-scaled index core as a
portfolio module with walk-forward validation; (2) layer the pullback
satellite funded by core cash; (3) pursue #56 to bring momentum in.

## Walk-forward validation of the regime core (PASSED, #58)

`scripts/regime_overlay_report.py` productionizes the overlay (module
`app/research/regime_overlay.py`, TDD) and walk-forward-validates it: exposure
weights are grid-searched on a training block, then measured on the NEXT
unseen block, rolled forward 4 times. Every fold, weights trained only on
prior data:

| test window | Sharpe (BH→overlay) | max DD (BH→overlay) | CAGR (BH→overlay) |
|---|---|---|---|
| 2016-07..2019-01 | 0.89 → 1.58 | 14.6% → 6.3% | 9.9% → 10.8% |
| 2019-01..2021-07 (COVID) | 0.81 → 1.00 | 38.4% → 26.6% | 17.1% → 16.4% |
| 2021-07..2024-01 | 1.02 → 1.63 | 17.2% → 12.0% | 13.9% → 13.4% |
| 2024-01..2026-07 | 0.41 → 0.51 | 15.8% → 9.3% | 4.7% → 3.3% |

**Better Sharpe AND lower drawdown in all 4 out-of-sample folds.** Return is
within ~1% (mixed sign). This is not a curve-fit — the risk-adjusted edge is a
real, out-of-sample property of scaling index exposure by regime. The core is
validated; next is layering the pullback satellite funded by the core's
choppy-regime cash.

## Core-satellite blend — pullback satellite adds NO value (#58, complete)

Built the blender (`app/research/core_satellite.py`, TDD) and extended
`swing_portfolio` to emit a daily equity curve. Blended the regime core with
the pullback satellite (`scripts/core_satellite_report.py`) over 2014-2026:

| core / satellite | CAGR | max DD | Sharpe |
|---|---|---|---|
| 100 / 0 (core only) | 9.3% | 20.3% | 0.93 |
| 90 / 10 | 8.9% | 21.0% | 0.96 |
| 80 / 20 | 8.5% | 22.7% | 0.97 |
| 70 / 30 | 8.0% | 24.4% | 0.95 |

**Adding pullback lowers return and raises drawdown; Sharpe is flat (+0.04 at
best, within noise).** A satellite only helps if it is higher-return OR
uncorrelated with the core. Pullback is neither — 4.3% standalone (below the
9.3% core) and positively correlated (both long Indian equity). Blending a
worse, correlated sleeve just dilutes toward its profile.

### Conclusion of the swing/core-satellite arc

- **The regime-scaled index core IS the deliverable** — a real, walk-forward-
  validated, deployable risk-adjusted improvement over buy-and-hold (~half the
  drawdown for ~1% CAGR give-up, better Sharpe out-of-sample in all 4 folds).
  It is a risk-management tool, not an alpha machine.
- **swing_pullback has no deployable role** — real per-trade edge, but too weak
  and too correlated to help standalone OR as a satellite. Shelved.
- **The satellite slot needs a higher-return or uncorrelated edge:**
  momentum_rank (pending survivorship-free data #56/#57) or a genuinely
  market-neutral / uncorrelated strategy. Long-only mean-reversion is a
  dead end for this role.

Honest bottom line, consistent with the user's own well-built fund portfolio:
active long-only edges rarely beat a good index holding; the durable win here
is disciplined risk management (regime-scaled exposure), which the core
delivers.

---

# Short-vol kill-screen — selling NIFTY weekly options: FAIL (#59)

**Date:** 2026-10-11 · **Issue:** #59

Question: is there enough premium in selling NIFTY weekly ATM options to
survive F&O costs and the crash tail — before paying for option-chain history?
Synthetic screen (`app/research/vol_premium.py`, `scripts/short_vol_lab.py`):
every 5 trading days sell an ATM straddle (or iron fly) priced by Black-Scholes
at INDIA VIX x `iv_scale`, hold to expiry, net of brokerage, STT, exchange and
SEBI charges, stamp duty, GST and slippage. Data: NIFTY + INDIA VIX daily
closes, 2019-02-11 → 2026-07-22, 368 cycles.

The screen is biased in the strategy's favour (VIX sits above ATM implied vol,
no skew on the wings, no intraday stops or margin calls), so the pre-registered
rule reads the haircut rows: **`iv_scale=0.90` with bootstrap `ci_low <= 0` →
short vol is dead; do not buy option data, do not build it.**

## Result (return on margin per cycle, 1 lot)

| config | win% | mean % | ci_low | mean Rs | worst Rs | max DD / margin |
|---|---|---|---|---|---|---|
| straddle iv=1.00 | 64.4% | 1.93 | 0.59 | 2,509 | -105,237 | -1.19x |
| straddle iv=0.90 | 60.3% | 0.30 | **-1.04** | 347 | -107,601 | -1.46x |
| iron fly 2% iv=1.00 | 47.8% | 5.39 | -5.04 | 468 | -16,168 | -13.21x |
| iron fly 2% iv=0.90 | 40.2% | -19.72 | **-27.33** | -1,695 | -17,974 | -66.54x |
| iron fly 3% iv=0.90 | 51.1% | -5.39 | **-11.27** | -860 | -29,519 | -19.58x |

Raw premium: VIX − realized vol = +3.19 vol points on average; implied above
realized in 79% of cycles.

## Verdict: FAIL — every haircut row has ci_low below zero

- **The whole edge is one unobservable assumption.** Naked-straddle mean
  Rs/cycle by haircut: 2,509 (1.00) → 1,428 (0.95, ci_low −0.21) → 347 (0.90)
  → −735 (0.85). Break-even is near 0.885; a 10% haircut removes ~86% of the
  profit. Costs are not the issue: lot 75 vs 65, premium STT 0.10% vs 0.15%,
  and slippage 0–2 pts/leg each move the mean by under Rs 200.
- **Not a start-day artifact.** Shifting the cycle start across all 5 phases at
  iv=0.90 gives ci_low −1.30 to −0.51 — below zero every time.
- **The tail alone is disqualifying for a naked straddle.** The worst cycle
  costs 75% to 132% of margin depending on phase; in 3 of 5 phases a single
  week loses more than the full margin (base phase: the week from 2020-03-11,
  NIFTY −19%).
- **Capping the tail removes the edge.** The grid's iron-fly haircut rows price
  wings at 1.0 x VIX against a 0.9 x body (a harsh skew penalty). With wings at
  the same vol as the body, iv=0.90 gives −278 / +36 / +278 Rs per cycle for
  2% / 3% / 4% wings, each ± Rs 800–1,300 — indistinguishable from zero.

**Decision:** short vol is dead for us per the pre-registered rule. No option
data purchase, no build. Only real expired-option prices showing weekly ATM IV
above ~0.96 x VIX could reopen it, and VIX (built from the OTM strip) normally
sits further above ATM implied vol than that.

Caveats: index daily candles end 2026-07-22; the stress checks above (haircut
grid, phase shift, same-vol wings) were ad hoc runs of `simulate_short_vol`,
not CLI flags; the 12%-of-notional naked margin is unverified against Dhan's
calculator (results are per-margin, so it scales the %, not the sign).

---

## Weekly paper journal — news+formula swing (`weekly_news_swing`)

Paper only. One line per weekly run. Tally after ~8 weeks (started 2026-08-16).

| Week | Date | Regime | Action | Running P&L |
|---|---|---|---|---|
| 5 | 2026-09-14 | range | Closed COFORGE -134 (chairman resigned over internal-audit disclosure gaps, -9% intraday 09-09). Held BHEL (+2.4%, Dangote + Hindalco orders). Opened FINCABLES 5@1424 (Q1FY27 PAT +59% YoY, fibre capex doubling) and CHENNPETRO 5@1572.9 (refining margin spike, Navratna). | -539 |
| 6 | 2026-09-22 | range | Closed CHENNPETRO -905 (-11.5%): 8% stop breached AND thesis reversed — Brent fell to $95.6 (-4.7% in a day) as Hormuz flows hit a 6-month high, unwinding the crude-spike trade that drove the entry. Held BHEL (+1.1%, still leaderboard #7) and FINCABLES (+3.1%, leaderboard #3, at 52w highs, FMEG roadmap Rs270→400cr FY27). Opened BEML 3@2096.8 (Rs 5,400cr NHSRCL bullet-train order on 09-18 = 124% of FY26 revenue; RSI 60, -6.2% from 52w high). | -1322 |
