"""Synthetic NIFTY short-volatility lab (variance risk premium screen).

Question: is there enough premium in selling NIFTY weekly ATM options to
survive Indian F&O costs and the crash tail — BEFORE paying for real
option-chain history?

Option SELLING is the only retail options approach with a structural reason
to earn: implied volatility is, on average, priced above subsequently
realized volatility (buyers pay for insurance). Option BUYING is the other
side of that trade and carries negative expected value by construction.

Method (deliberately simple, deliberately documented):
- Every `hold_days` trading days, at the close, sell an ATM straddle
  (strike = spot rounded to `strike_step`) expiring `hold_days` later, priced
  with Black-Scholes at sigma = INDIA VIX x `iv_scale`, r = 0, time measured
  in calendar days / 365 (how VIX itself annualizes).
- Optional iron fly: buy wings at strike +/- `wing_pct`% of spot, priced at
  sigma = VIX x `wing_iv_scale`.
- Hold to expiry; settle on the expiry-day close (intrinsic value).
- Subtract slippage per leg and Indian F&O costs (OptionCostConfig).

KNOWN OPTIMISTIC BIASES — a pass here is necessary, NOT sufficient:
1. INDIA VIX is built from the OTM strip and normally sits ABOVE ATM implied
   vol, so pricing ATM at VIX overstates the premium collected. Run with
   iv_scale < 1 (e.g. 0.9) to see how much of the edge is this bias.
2. No skew: real OTM put wings cost more than VIX implies (iron fly too rosy).
3. Daily closes only: no intraday stop-outs, no margin calls, no gap-at-open
   adjustment risk mid-week.
4. NIFTY weekly options only exist from Feb 2019; earlier windows measure
   the premium, not a tradable instrument.

A FAIL here (even with these biases in its favour) kills short-vol cheaply.
A PASS means: obtain real expired-option prices and re-test before any money.

Pure over pandas inputs; no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OptionCostConfig:
    """NSE index-option costs on Dhan. STT defaults are the rates in force
    from 1-Apr-2026 (Budget 2026: premium 0.1% -> 0.15%, exercise 0.125% ->
    0.15%), applied to the whole history — conservative for earlier years."""

    brokerage_per_order: float = 20.0
    stt_sell_premium_pct: float = 0.15
    stt_exercise_intrinsic_pct: float = 0.15  # long ITM legs at expiry
    nse_txn_premium_pct: float = 0.03503
    sebi_fee_pct: float = 0.0001
    stamp_duty_buy_pct: float = 0.003
    gst_pct: float = 18.0


@dataclass(frozen=True)
class ShortVolConfig:
    hold_days: int = 5
    strike_step: float = 50.0
    iv_scale: float = 1.0
    wing_pct: float | None = None  # None = naked straddle
    wing_iv_scale: float = 1.0
    lot_size: int = 65
    slippage_pts_per_leg: float = 0.5
    naked_margin_pct: float = 12.0  # of notional; SPAN+exposure, approximate
    costs: OptionCostConfig = field(default_factory=OptionCostConfig)


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(spot: float, strike: float, sigma: float, t: float, call: bool) -> float:
    """Black-Scholes price with r = q = 0."""
    if t <= 0 or sigma <= 0:
        return max(0.0, spot - strike) if call else max(0.0, strike - spot)
    vol = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + 0.5 * vol * vol) / vol
    d2 = d1 - vol
    if call:
        return spot * _ncdf(d1) - strike * _ncdf(d2)
    return strike * _ncdf(-d2) - spot * _ncdf(-d1)


def _costs(
    sold_premium: float,
    bought_premium: float,
    long_intrinsic: float,
    orders: int,
    lot: int,
    c: OptionCostConfig,
) -> float:
    """Rupee costs for one round of a hold-to-expiry structure."""
    sell_val = sold_premium * lot
    buy_val = bought_premium * lot
    brokerage = c.brokerage_per_order * orders
    stt = sell_val * c.stt_sell_premium_pct / 100
    stt += long_intrinsic * lot * c.stt_exercise_intrinsic_pct / 100
    txn = (sell_val + buy_val) * c.nse_txn_premium_pct / 100
    sebi = (sell_val + buy_val) * c.sebi_fee_pct / 100
    stamp = buy_val * c.stamp_duty_buy_pct / 100
    gst = (brokerage + txn + sebi) * c.gst_pct / 100
    return brokerage + stt + txn + sebi + stamp + gst


def simulate_short_vol(
    spot: pd.Series, vix: pd.Series, config: ShortVolConfig | None = None
) -> pd.DataFrame:
    """Non-overlapping hold-to-expiry short straddles / iron flies.

    `spot` and `vix` are daily closes indexed by trading date. Returns one row
    per cycle with rupee P&L per lot and `net_return_pct` on margin (the
    column the expectancy/edge-report tooling consumes).
    """
    cfg = config or ShortVolConfig()
    df = pd.concat({"spot": spot, "vix": vix}, axis=1).dropna().sort_index()
    dates = pd.to_datetime(pd.Index(df.index))
    s = df["spot"].to_numpy(dtype=float)
    v = df["vix"].to_numpy(dtype=float)
    log_ret = np.diff(np.log(s), prepend=np.nan)

    rows: list[dict[str, Any]] = []
    for i in range(0, len(df) - cfg.hold_days, cfg.hold_days):
        j = i + cfg.hold_days
        s0, s1 = s[i], s[j]
        t = max((dates[j] - dates[i]).days, 1) / 365.0
        sigma = v[i] / 100 * cfg.iv_scale
        k = round(s0 / cfg.strike_step) * cfg.strike_step

        straddle = bs_price(s0, k, sigma, t, True) + bs_price(s0, k, sigma, t, False)
        payoff = abs(s1 - k)
        wings = 0.0
        long_intrinsic = 0.0
        legs = 2
        margin = s0 * cfg.lot_size * cfg.naked_margin_pct / 100
        if cfg.wing_pct is not None:
            w = max(
                cfg.strike_step,
                round(s0 * cfg.wing_pct / 100 / cfg.strike_step) * cfg.strike_step,
            )
            ws = v[i] / 100 * cfg.wing_iv_scale
            wings = bs_price(s0, k + w, ws, t, True) + bs_price(s0, k - w, ws, t, False)
            long_intrinsic = max(0.0, s1 - (k + w)) + max(0.0, (k - w) - s1)
            payoff -= long_intrinsic
            legs = 4

        credit = straddle - wings
        pnl_pts = credit - cfg.slippage_pts_per_leg * legs - payoff
        if cfg.wing_pct is not None:
            # defined-risk: margin ~= max loss (wing width less credit)
            margin = max(w - credit, cfg.strike_step) * cfg.lot_size
        cost = _costs(straddle, wings, long_intrinsic, legs, cfg.lot_size, cfg.costs)
        pnl_rs = pnl_pts * cfg.lot_size - cost

        # RMS around zero, not std: de-meaning a 5-return window calls a
        # one-way week "low vol" and overstates the premium over realized.
        window = log_ret[i + 1 : j + 1]
        realized = (
            float(math.sqrt(np.mean(window**2) * 252) * 100) if len(window) else 0.0
        )
        rows.append(
            {
                "strategy_id": "short_iron_fly"
                if cfg.wing_pct is not None
                else "short_straddle",
                "timestamp": dates[i],
                "expiry": dates[j],
                "spot": s0,
                "strike": k,
                "vix": v[i],
                "realized_vol": realized,
                "move_pct": (s1 / s0 - 1) * 100,
                "credit_pts": credit,
                "payoff_pts": payoff,
                "pnl_pts": pnl_pts,
                "cost_rs": cost,
                "pnl_rs": pnl_rs,
                "margin_rs": margin,
                "net_return_pct": pnl_rs / margin * 100,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ShortVolSummary:
    n: int
    win_rate: float
    mean_pnl_rs: float
    median_pnl_rs: float
    total_pnl_rs: float
    worst_pnl_rs: float
    max_drawdown_rs: float  # cumulative P&L at 1 lot, peak-to-trough
    max_drawdown_x_margin: float  # drawdown / median margin
    mean_vix_minus_realized: float  # vol points; the raw premium
    pct_implied_above_realized: float
    yearly_pnl_rs: dict[int, float]


def summarize(trades: pd.DataFrame) -> ShortVolSummary:
    pnl = trades["pnl_rs"]
    cum = pnl.cumsum()
    dd = float((cum - cum.cummax().clip(lower=0)).min())
    spread = trades["vix"] - trades["realized_vol"]
    yearly = pnl.groupby(pd.to_datetime(trades["timestamp"]).dt.year).sum()
    return ShortVolSummary(
        n=len(trades),
        win_rate=float((pnl > 0).mean()),
        mean_pnl_rs=float(pnl.mean()),
        median_pnl_rs=float(pnl.median()),
        total_pnl_rs=float(pnl.sum()),
        worst_pnl_rs=float(pnl.min()),
        max_drawdown_rs=dd,
        max_drawdown_x_margin=dd / float(trades["margin_rs"].median()),
        mean_vix_minus_realized=float(spread.mean()),
        pct_implied_above_realized=float((spread > 0).mean()),
        yearly_pnl_rs={
            int(y): round(float(x), 0)
            for y, x in zip(yearly.index.tolist(), yearly.tolist(), strict=True)
        },
    )
