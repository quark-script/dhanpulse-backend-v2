"""Regime-attributed performance reporting (issue #31).

Classifies each trading day into a market regime — bull, bear, volatile,
or range-bound — from NIFTY 50 trend + India VIX level, then buckets
already-run backtest trades by the regime (and by F&O expiry week) in
effect on their entry date, recomputing BacktestMetrics per bucket via
the existing compute_metrics().

Regime classification is volatility-first: a HIGH/EXTREME VIX day is
always "volatile" regardless of trend, since elevated volatility is the
dominant risk factor issue #31 calls out (see
docs/INTRADAY_TRADING_PLATFORM_ROADMAP.md "Regime Risk"). Otherwise the
day is classified by its trailing N-day NIFTY return: bull/bear above
the configured threshold, range-bound otherwise. This priority order
(VIX overrides trend) isn't specified in the issue — it's the most
defensible reading of "VIX + trend" and is called out here so it can be
revisited.

Expiry-week detection assumes the long-standing NSE monthly F&O expiry
convention (last Thursday of the calendar month) — it does not model
the weekly index-options expiry day, which has changed multiple times
across exchanges/years and isn't relevant to this stock-level backtest.
"""

from __future__ import annotations

import calendar
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import pandas as pd

from app.backtesting.engine import BacktestMetrics, BacktestTrade, compute_metrics
from app.domain.enums import VIXLevel
from app.services.vix import classify_vix


class MarketRegime(StrEnum):
    BULL = "bull"
    BEAR = "bear"
    VOLATILE = "volatile"
    RANGE = "range"


@dataclass
class RegimeConfig:
    """Thresholds for classifying a day's regime."""

    trend_window_days: int = 20
    bull_threshold_pct: float = 3.0
    bear_threshold_pct: float = -3.0


def classify_regime(
    trend_return_pct: float, vix_level: VIXLevel, config: RegimeConfig | None = None
) -> MarketRegime:
    """Classify a single day's regime from its trailing trend return and VIX level."""
    config = config or RegimeConfig()
    if vix_level in (VIXLevel.HIGH, VIXLevel.EXTREME):
        return MarketRegime.VOLATILE
    if trend_return_pct > config.bull_threshold_pct:
        return MarketRegime.BULL
    if trend_return_pct < config.bear_threshold_pct:
        return MarketRegime.BEAR
    return MarketRegime.RANGE


def build_regime_calendar(
    nifty_daily_close: pd.Series,
    vix_daily_close: pd.Series,
    config: RegimeConfig | None = None,
) -> pd.Series:
    """Build a date -> MarketRegime calendar.

    nifty_daily_close and vix_daily_close must be indexed by date (or
    datetime — only the date component is used), sorted ascending. Days
    in the first trend_window_days of nifty_daily_close (insufficient
    trailing history) are omitted from the result, as are days with no
    VIX reading.
    """
    config = config or RegimeConfig()
    nifty = nifty_daily_close.copy()
    nifty.index = pd.to_datetime(nifty.index).date
    vix = vix_daily_close.copy()
    vix.index = pd.to_datetime(vix.index).date

    trend_return = nifty.pct_change(config.trend_window_days) * 100
    vix_aligned = vix.reindex(nifty.index).ffill()

    regimes: dict[date, MarketRegime] = {}
    for day, ret in trend_return.items():
        vix_val = vix_aligned.get(day)
        if pd.isna(ret) or vix_val is None or pd.isna(vix_val):
            continue
        level = classify_vix(float(vix_val))
        regimes[day] = classify_regime(float(ret), level, config)

    return pd.Series(regimes, name="regime").sort_index()


def is_expiry_week(day: date) -> bool:
    """True if `day` falls in the Mon-Fri week containing the month's last Thursday."""
    last_day = calendar.monthrange(day.year, day.month)[1]
    last_thursday = last_day
    while date(day.year, day.month, last_thursday).weekday() != calendar.THURSDAY:
        last_thursday -= 1
    expiry = date(day.year, day.month, last_thursday)
    week_start = expiry.toordinal() - expiry.weekday()
    return week_start <= day.toordinal() <= week_start + 4


def attribute_by_regime(
    trades: list[BacktestTrade],
    regime_calendar: pd.Series,
    strategy_id: str = "",
) -> dict[str, BacktestMetrics]:
    """Bucket trades by the regime in effect on their entry date and recompute metrics."""
    buckets: dict[str, list[BacktestTrade]] = defaultdict(list)
    for trade in trades:
        regime = regime_calendar.get(trade.entry_time.date())
        if regime is None:
            continue
        buckets[regime.value].append(trade)
    return {name: compute_metrics(ts, strategy_id) for name, ts in buckets.items()}


def attribute_by_expiry_week(
    trades: list[BacktestTrade], strategy_id: str = ""
) -> dict[str, BacktestMetrics]:
    """Bucket trades by whether their entry date falls in an expiry week."""
    buckets: dict[str, list[BacktestTrade]] = defaultdict(list)
    for trade in trades:
        key = "expiry_week" if is_expiry_week(trade.entry_time.date()) else "non_expiry_week"
        buckets[key].append(trade)
    return {name: compute_metrics(ts, strategy_id) for name, ts in buckets.items()}
