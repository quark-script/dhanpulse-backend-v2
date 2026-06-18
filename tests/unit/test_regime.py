"""Tests for regime-attributed performance reporting (issue #31)."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from app.backtesting.engine import BacktestTrade
from app.backtesting.regime import (
    MarketRegime,
    RegimeConfig,
    attribute_by_expiry_week,
    attribute_by_regime,
    build_regime_calendar,
    classify_regime,
    is_expiry_week,
)
from app.domain.enums import DirectionType, VIXLevel


def _trade(day: date, net_pnl: float) -> BacktestTrade:
    trade = BacktestTrade(
        symbol="TEST",
        direction=DirectionType.LONG,
        strategy_id="orb",
        entry_price=100.0,
        entry_time=datetime.combine(day, datetime.min.time()),
        exit_price=101.0,
        exit_time=datetime.combine(day, datetime.min.time()) + timedelta(minutes=30),
    )
    trade.net_pnl = net_pnl
    trade.gross_pnl = net_pnl
    trade.net_return_pct = net_pnl / 100.0
    trade.gross_return_pct = net_pnl / 100.0
    return trade


class TestClassifyRegime:
    def test_high_vix_is_volatile_even_in_uptrend(self):
        assert classify_regime(10.0, VIXLevel.HIGH) == MarketRegime.VOLATILE

    def test_extreme_vix_is_volatile_even_in_downtrend(self):
        assert classify_regime(-10.0, VIXLevel.EXTREME) == MarketRegime.VOLATILE

    def test_strong_uptrend_is_bull(self):
        assert classify_regime(5.0, VIXLevel.NORMAL) == MarketRegime.BULL

    def test_strong_downtrend_is_bear(self):
        assert classify_regime(-5.0, VIXLevel.NORMAL) == MarketRegime.BEAR

    def test_flat_trend_is_range(self):
        assert classify_regime(0.5, VIXLevel.LOW) == MarketRegime.RANGE

    def test_custom_thresholds(self):
        config = RegimeConfig(bull_threshold_pct=1.0, bear_threshold_pct=-1.0)
        assert classify_regime(1.5, VIXLevel.LOW, config) == MarketRegime.BULL


class TestBuildRegimeCalendar:
    def test_warmup_days_excluded(self):
        days = pd.date_range("2025-01-01", periods=30, freq="D")
        nifty = pd.Series(20000.0, index=days)
        vix = pd.Series(15.0, index=days)
        calendar = build_regime_calendar(nifty, vix, RegimeConfig(trend_window_days=20))
        assert len(calendar) == 10
        assert calendar.index.min() == days[20].date()

    def test_uptrend_classified_bull(self):
        days = pd.date_range("2025-01-01", periods=25, freq="D")
        nifty = pd.Series([20000.0 * (1.01**i) for i in range(25)], index=days)
        vix = pd.Series(15.0, index=days)
        calendar = build_regime_calendar(nifty, vix, RegimeConfig(trend_window_days=20))
        assert (calendar == MarketRegime.BULL).all()

    def test_high_vix_overrides_uptrend(self):
        days = pd.date_range("2025-01-01", periods=25, freq="D")
        nifty = pd.Series([20000.0 * (1.01**i) for i in range(25)], index=days)
        vix = pd.Series(30.0, index=days)
        calendar = build_regime_calendar(nifty, vix, RegimeConfig(trend_window_days=20))
        assert (calendar == MarketRegime.VOLATILE).all()

    def test_missing_vix_day_is_forward_filled(self):
        days = pd.date_range("2025-01-01", periods=25, freq="D")
        nifty = pd.Series(20000.0, index=days)
        vix_days = days.delete(22)  # drop one day mid-series
        vix = pd.Series(15.0, index=vix_days)
        calendar = build_regime_calendar(nifty, vix, RegimeConfig(trend_window_days=20))
        assert len(calendar) == 5


class TestIsExpiryWeek:
    def test_last_thursday_is_in_expiry_week(self):
        # January 2025's last Thursday is the 30th.
        assert is_expiry_week(date(2025, 1, 30)) is True

    def test_day_in_same_week_as_last_thursday(self):
        # Monday of that same week.
        assert is_expiry_week(date(2025, 1, 27)) is True

    def test_day_outside_expiry_week(self):
        assert is_expiry_week(date(2025, 1, 6)) is False


class TestAttributeByRegime:
    def test_buckets_trades_by_regime(self):
        calendar = pd.Series(
            {
                date(2025, 1, 1): MarketRegime.BULL,
                date(2025, 1, 2): MarketRegime.BEAR,
            }
        )
        trades = [_trade(date(2025, 1, 1), 100.0), _trade(date(2025, 1, 2), -50.0)]
        result = attribute_by_regime(trades, calendar)
        assert result["bull"].total_trades == 1
        assert result["bear"].total_trades == 1
        assert result["bull"].total_net_pnl == 100.0
        assert result["bear"].total_net_pnl == -50.0

    def test_trades_outside_calendar_are_dropped(self):
        calendar = pd.Series({date(2025, 1, 1): MarketRegime.BULL})
        trades = [_trade(date(2025, 1, 1), 100.0), _trade(date(2025, 6, 1), 10.0)]
        result = attribute_by_regime(trades, calendar)
        assert set(result.keys()) == {"bull"}
        assert result["bull"].total_trades == 1

    def test_empty_trades_returns_empty_dict(self):
        calendar = pd.Series({date(2025, 1, 1): MarketRegime.BULL})
        assert attribute_by_regime([], calendar) == {}


class TestAttributeByExpiryWeek:
    def test_buckets_into_expiry_and_non_expiry(self):
        trades = [
            _trade(date(2025, 1, 30), 100.0),  # expiry week
            _trade(date(2025, 1, 6), -20.0),  # not expiry week
        ]
        result = attribute_by_expiry_week(trades)
        assert result["expiry_week"].total_trades == 1
        assert result["non_expiry_week"].total_trades == 1

    def test_empty_trades_returns_empty_dict(self):
        assert attribute_by_expiry_week([]) == {}
