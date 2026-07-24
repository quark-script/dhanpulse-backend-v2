"""Blend a core and a satellite equity curve into one portfolio.

Core = the regime-scaled index (steady, drawdown-controlled). Satellite = an
edge portfolio (e.g. swing_pullback), which is capital-inefficient alone but
whose idle-cash problem the core covers. This blends their daily returns at a
fixed weight (daily-rebalanced) over their overlapping dates and reports the
combined risk-adjusted profile — the test of whether the satellite adds value
ON TOP of the core, not just in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.research.regime_overlay import (
    annualized_sharpe,
    cagr_pct,
    max_drawdown_pct,
)


@dataclass(frozen=True)
class BlendResult:
    core_weight: float
    final_equity: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe: float
    n_days: int


def _daily_returns(
    dates: npt.NDArray[np.datetime64], equity: npt.NDArray[np.float64]
) -> pd.Series:
    # Normalize both curves to the IST calendar date so a UTC-anchored core
    # curve and a calendar-resampled satellite curve align on the same days.
    idx = pd.to_datetime(dates)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata")
    idx = idx.normalize().tz_localize(None)
    s = pd.Series(np.asarray(equity, dtype=float), index=idx)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def blend_core_satellite(
    core_dates: npt.NDArray[np.datetime64],
    core_equity: npt.NDArray[np.float64],
    sat_dates: npt.NDArray[np.datetime64],
    sat_equity: npt.NDArray[np.float64],
    *,
    core_weight: float,
) -> BlendResult:
    """Fixed-weight daily-rebalanced blend over overlapping dates.

    ``core_weight`` is the fraction in the core; the rest is the satellite.
    Blended daily return = w * core_ret + (1 - w) * sat_ret.
    """
    core = _daily_returns(core_dates, core_equity)
    sat = _daily_returns(sat_dates, sat_equity)

    both = pd.DataFrame({"core": core, "sat": sat}).dropna()
    n_days = len(both)
    if n_days < 2:
        return BlendResult(core_weight, 1.0, 0.0, 0.0, 0.0, n_days)

    core_ret = both["core"].pct_change().fillna(0.0).to_numpy()
    sat_ret = both["sat"].pct_change().fillna(0.0).to_numpy()
    blended = core_weight * core_ret + (1.0 - core_weight) * sat_ret
    equity = np.cumprod(1.0 + blended)

    years = (both.index[-1] - both.index[0]).days / 365.25
    return BlendResult(
        core_weight=core_weight,
        final_equity=float(equity[-1]),
        cagr_pct=cagr_pct(equity, years),
        max_drawdown_pct=max_drawdown_pct(equity),
        sharpe=annualized_sharpe(blended),
        n_days=n_days,
    )
