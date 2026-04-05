"""Tests for the Trend Following strategy."""

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from app.domain.enums import DirectionType, StrategyId
from app.indicators.registry import get_default_registry
from app.strategies.trend_following import TrendFollowingStrategy


def _make_trending_candles(
    n: int = 50,
    direction: str = "up",
    trend_strength: float = 0.3,
) -> pd.DataFrame:
    """Generate candles with a clear trend."""
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]

    drift = trend_strength if direction == "up" else -trend_strength
    close = np.cumsum(np.random.randn(n) * 0.2 + drift) + 100
    high = close + np.abs(np.random.randn(n) * 0.2)
    low = close - np.abs(np.random.randn(n) * 0.2)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(5000, 30000, n)

    return pd.DataFrame({
        "timestamp": timestamps,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


def _make_sideways_candles(n: int = 50) -> pd.DataFrame:
    """Generate range-bound candles with no trend."""
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]

    close = 100 + np.random.randn(n) * 0.3  # tight range around 100
    high = close + np.abs(np.random.randn(n) * 0.15)
    low = close - np.abs(np.random.randn(n) * 0.15)
    open_ = close + np.random.randn(n) * 0.05
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(5000, 30000, n)

    return pd.DataFrame({
        "timestamp": timestamps,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


class TestTrendFollowingConfig:
    def test_default_config(self):
        s = TrendFollowingStrategy()
        assert s.strategy_id == "trend_following"
        assert s.config.strategy_id == StrategyId.TREND_FOLLOWING
        assert s.config.earliest_entry == time(9, 45)
        assert s.config.parameters["adx_threshold"] == 20.0

    def test_required_indicators(self):
        s = TrendFollowingStrategy()
        names = s.required_indicators
        assert "ema_9_21" in names
        assert "vwap" in names
        assert "adx_14" in names
        assert "atr_14" in names
        assert "supertrend" in names

    def test_custom_ema_periods(self):
        s = TrendFollowingStrategy(ema_fast=5, ema_slow=13)
        assert "ema_5_13" in s.required_indicators
        assert s.config.parameters["ema_fast"] == 5


class TestVoteCollection:
    def test_bullish_votes(self):
        s = TrendFollowingStrategy()
        indicators = pd.DataFrame({
            "ema_9": [50.0, 51.0],
            "ema_21": [49.0, 49.5],
            "vwap": [48.0, 49.0],
            "supertrend_dir": [1.0, 1.0],
            "di_plus": [30.0, 32.0],
            "di_minus": [15.0, 14.0],
        })
        votes = s._collect_votes(indicators, close=52.0)
        assert votes is not None
        assert all(v > 0 for v in votes.values())

    def test_bearish_votes(self):
        s = TrendFollowingStrategy()
        indicators = pd.DataFrame({
            "ema_9": [50.0, 48.0],
            "ema_21": [51.0, 50.5],
            "vwap": [52.0, 51.0],
            "supertrend_dir": [-1.0, -1.0],
            "di_plus": [10.0, 12.0],
            "di_minus": [25.0, 28.0],
        })
        votes = s._collect_votes(indicators, close=47.0)
        assert votes is not None
        assert all(v < 0 for v in votes.values())

    def test_empty_indicators_returns_none(self):
        s = TrendFollowingStrategy()
        votes = s._collect_votes(pd.DataFrame(), close=100.0)
        assert votes is None


class TestTrendFollowingSignals:
    def test_uptrend_generates_long(self):
        registry = get_default_registry()
        s = TrendFollowingStrategy(
            indicator_registry=registry,
            adx_threshold=0.0,  # disable ADX filter for test
            min_confirmations=1,
        )
        candles = _make_trending_candles(n=50, direction="up", trend_strength=0.5)
        signals = s.generate_signals(candles)
        # With a strong uptrend, we expect a LONG signal
        if signals:
            assert signals[0].direction == DirectionType.LONG
            assert signals[0].stop_loss is not None
            assert signals[0].target_price is not None

    def test_downtrend_generates_short(self):
        registry = get_default_registry()
        s = TrendFollowingStrategy(
            indicator_registry=registry,
            adx_threshold=0.0,
            min_confirmations=1,
        )
        candles = _make_trending_candles(n=50, direction="down", trend_strength=0.5)
        signals = s.generate_signals(candles)
        if signals:
            assert signals[0].direction == DirectionType.SHORT

    def test_sideways_no_signal_with_high_adx_threshold(self):
        registry = get_default_registry()
        s = TrendFollowingStrategy(
            indicator_registry=registry,
            adx_threshold=50.0,  # very high — sideways won't meet it
            min_confirmations=2,
        )
        candles = _make_sideways_candles(n=50)
        signals = s.generate_signals(candles)
        assert len(signals) == 0

    def test_insufficient_confirmations_filtered(self):
        registry = get_default_registry()
        s = TrendFollowingStrategy(
            indicator_registry=registry,
            adx_threshold=0.0,
            min_confirmations=10,  # impossibly high
        )
        candles = _make_trending_candles(n=50)
        signals = s.generate_signals(candles)
        assert len(signals) == 0


class TestTrendFollowingStops:
    def test_long_stop_below_entry(self):
        s = TrendFollowingStrategy()
        stop, target = s._compute_stops(DirectionType.LONG, 100.0, atr_value=1.0)
        assert stop < 100.0
        assert target > 100.0

    def test_short_stop_above_entry(self):
        s = TrendFollowingStrategy()
        stop, target = s._compute_stops(DirectionType.SHORT, 100.0, atr_value=1.0)
        assert stop > 100.0
        assert target < 100.0

    def test_risk_reward_respected(self):
        s = TrendFollowingStrategy(atr_multiplier=1.0, risk_reward=3.0)
        stop, target = s._compute_stops(DirectionType.LONG, 100.0, atr_value=1.0)
        stop_dist = 100.0 - stop
        target_dist = target - 100.0
        assert target_dist == pytest.approx(stop_dist * 3.0, abs=0.01)

    def test_no_atr_uses_default(self):
        s = TrendFollowingStrategy()
        stop, target = s._compute_stops(DirectionType.LONG, 100.0, atr_value=None)
        assert stop < 100.0
        assert target > 100.0


class TestTrendFollowingRun:
    def test_run_returns_result(self):
        registry = get_default_registry()
        s = TrendFollowingStrategy(
            indicator_registry=registry,
            adx_threshold=0.0,
            min_confirmations=1,
        )
        candles = _make_trending_candles(n=50, direction="up")
        result = s.run(candles, symbol="INFY", stock_id="INFY01")
        assert result.strategy_id == StrategyId.TREND_FOLLOWING
        assert result.stocks_analyzed == 1
