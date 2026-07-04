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
