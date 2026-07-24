"""Regime-scaled index overlay — the risk-adjusted 'core' of the portfolio.

Instead of picking stocks, this dials broad index exposure up and down with the
market regime: fully invested in bull, scaled back in choppy/volatile, in cash
during bear. Idle cash earns a liquid-fund yield. Exposure on day *t* is set by
day *t-1*'s regime — never today's — so there is no look-ahead.

In backtest (NIFTY 2014-2026, net of costs) this nearly halves max drawdown
(~38% -> ~20%) for ~1.5% CAGR give-up and lifts Sharpe ~0.76 -> ~1.0, robust
across sub-periods. See app/research/FINDINGS.md. Pure over its inputs; the DB
wiring lives in scripts/regime_overlay_report.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class RegimeExposure:
    """Map a regime label to a target index weight in [0, 1].

    Regimes absent from the map default to ``default`` (fully invested), so an
    unclassified day never silently parks capital in cash.
    """

    weights: dict[str, float] = field(default_factory=dict)
    default: float = 1.0

    def weight_for(self, regime: object) -> float:
        return self.weights.get(str(regime), self.default)


@dataclass(frozen=True)
class OverlayResult:
    final_equity: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe: float
    avg_exposure: float
    annual_turnover: float
    equity_curve: npt.NDArray[np.float64]


def cagr_pct(equity: npt.NDArray[np.float64], years: float) -> float:
    """Compound annual growth rate of an equity curve, in percent."""
    if years <= 0 or len(equity) == 0 or equity[0] <= 0 or equity[-1] <= 0:
        return 0.0
    ratio = float(equity[-1]) / float(equity[0])
    return float((ratio ** (1.0 / years) - 1.0) * 100.0)


def max_drawdown_pct(equity: npt.NDArray[np.float64]) -> float:
    """Largest peak-to-trough decline of an equity curve, in percent."""
    if len(equity) == 0:
        return 0.0
    peak = equity[0]
    worst = 0.0
    for v in equity:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, float((peak - v) / peak * 100.0))
    return worst


def annualized_sharpe(daily_returns: npt.NDArray[np.float64]) -> float:
    """Annualized Sharpe (risk-free = 0). Zero when there is no variation."""
    if len(daily_returns) == 0:
        return 0.0
    sd = float(np.std(daily_returns))
    if sd == 0.0:
        return 0.0
    return float(np.mean(daily_returns)) / sd * float(np.sqrt(TRADING_DAYS))


def simulate_regime_overlay(
    daily: pd.DataFrame,
    exposure: RegimeExposure,
    *,
    cash_annual_yield_pct: float = 6.0,
    rebalance_cost_bps: float = 5.0,
) -> OverlayResult:
    """Simulate a regime-scaled index position.

    ``daily`` needs columns ``timestamp``, ``close``, ``regime`` (one row per
    trading day, ascending). Exposure on each day is set by the PRIOR day's
    regime; the first day defaults to fully invested. Portfolio daily return =
    weight * index_return + (1 - weight) * cash_yield - turnover * cost.
    """
    daily = daily.sort_values("timestamp").reset_index(drop=True)
    n = len(daily)
    if n < 2:
        return OverlayResult(
            final_equity=1.0,
            cagr_pct=0.0,
            max_drawdown_pct=0.0,
            sharpe=0.0,
            avg_exposure=1.0,
            annual_turnover=0.0,
            equity_curve=np.array([1.0]),
        )

    index_ret = daily["close"].pct_change().fillna(0.0).to_numpy(dtype=float)
    # Exposure set by the prior day's regime (shift 1); day 0 -> default.
    prior_regime = daily["regime"].shift(1)
    weight = prior_regime.map(exposure.weight_for).fillna(exposure.default).to_numpy(
        dtype=float
    )

    cash_daily = cash_annual_yield_pct / 100.0 / TRADING_DAYS
    cost = rebalance_cost_bps / 10_000.0
    turnover = np.abs(np.diff(weight, prepend=weight[0]))

    port_ret = weight * index_ret + (1.0 - weight) * cash_daily - turnover * cost
    equity = np.cumprod(1.0 + port_ret)

    years = (
        pd.Timestamp(daily["timestamp"].iloc[-1])
        - pd.Timestamp(daily["timestamp"].iloc[0])
    ).days / 365.25

    return OverlayResult(
        final_equity=float(equity[-1]),
        cagr_pct=cagr_pct(equity, years),
        max_drawdown_pct=max_drawdown_pct(equity),
        sharpe=annualized_sharpe(port_ret),
        avg_exposure=float(np.mean(weight)),
        annual_turnover=float(turnover.sum() / years) if years > 0 else 0.0,
        equity_curve=equity,
    )
