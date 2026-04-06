"""Tests for the Mean Reversion strategy."""

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from app.domain.enums import DirectionType, StrategyId
from app.indicators.registry import get_default_registry
from app.strategies.mean_reversion import MeanReversionStrategy


def _make_oversold_candles(n: int = 50) -> pd.DataFrame:
    """Generate candles with a sharp drop (oversold condition)."""
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    # Start at 100, drop sharply
    close = 100 - np.cumsum(np.abs(np.random.randn(n) * 0.4))
    high = close + np.abs(np.random.randn(n) * 0.15)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(5000, 30000, n)
    return pd.DataFrame({
        "timestamp": timestamps, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })


def _make_overbought_candles(n: int = 50) -> pd.DataFrame:
    """Generate candles with a sharp rally (overbought condition)."""
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    close = 100 + np.cumsum(np.abs(np.random.randn(n) * 0.4))
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.15)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(5000, 30000, n)
    return pd.DataFrame({
        "timestamp": timestamps, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })


def _make_neutral_candles(n: int = 50) -> pd.DataFrame:
    """Flat candles — no extreme."""
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    close = 100 + np.random.randn(n) * 0.1
    high = close + 0.1
    low = close - 0.1
    volume = np.random.randint(5000, 30000, n)
    return pd.DataFrame({
        "timestamp": timestamps, "open": close.copy(), "high": high,
        "low": low, "close": close, "volume": volume,
    })


class TestMeanReversionConfig:
    def test_default_config(self):
        s = MeanReversionStrategy()
        assert s.strategy_id == "mean_reversion"
        assert s.config.strategy_id == StrategyId.MEAN_REVERSION
        assert s.config.parameters["rsi_oversold"] == 30.0
        assert s.config.parameters["rsi_overbought"] == 70.0

    def test_required_indicators(self):
        s = MeanReversionStrategy()
        names = s.required_indicators
        assert "rsi_14" in names
        assert "vwap" in names
        assert "bollinger" in names
        assert "adx_14" in names


class TestExtremeDetection:
    def test_oversold_detected(self):
        s = MeanReversionStrategy()
        direction = s._detect_extreme(
            rsi=22.0, bb_pct=0.05, close=98.0, vwap=100.0,
        )
        assert direction == DirectionType.LONG

    def test_overbought_detected(self):
        s = MeanReversionStrategy()
        direction = s._detect_extreme(
            rsi=78.0, bb_pct=0.95, close=102.0, vwap=100.0,
        )
        assert direction == DirectionType.SHORT

    def test_neutral_rsi_no_signal(self):
        s = MeanReversionStrategy()
        direction = s._detect_extreme(
            rsi=50.0, bb_pct=0.5, close=100.0, vwap=100.0,
        )
        assert direction is None

    def test_oversold_rsi_but_above_vwap_no_signal(self):
        s = MeanReversionStrategy()
        # RSI oversold but price above VWAP — conflicting
        direction = s._detect_extreme(
            rsi=25.0, bb_pct=0.05, close=101.0, vwap=100.0,
        )
        assert direction is None

    def test_bollinger_not_confirming_filters(self):
        s = MeanReversionStrategy(bb_extreme_pct=0.1)
        # RSI oversold, below VWAP, but Bollinger %B is 0.3 (not extreme)
        direction = s._detect_extreme(
            rsi=25.0, bb_pct=0.3, close=98.0, vwap=100.0,
        )
        assert direction is None


class TestMeanReversionStops:
    def test_long_target_toward_vwap(self):
        s = MeanReversionStrategy()
        stop, target = s._compute_stops(
            DirectionType.LONG, entry_price=98.0, vwap=100.0, atr=0.5,
        )
        assert stop < 98.0
        assert target > 98.0
        assert target < 100.0  # target is partial reversion, not full

    def test_short_target_toward_vwap(self):
        s = MeanReversionStrategy()
        stop, target = s._compute_stops(
            DirectionType.SHORT, entry_price=102.0, vwap=100.0, atr=0.5,
        )
        assert stop > 102.0
        assert target < 102.0
        assert target > 100.0

    def test_no_atr_uses_default(self):
        s = MeanReversionStrategy()
        stop, target = s._compute_stops(
            DirectionType.LONG, entry_price=98.0, vwap=100.0, atr=None,
        )
        assert stop < 98.0


class TestMeanReversionSignals:
    def test_oversold_candles_may_generate_long(self):
        registry = get_default_registry()
        s = MeanReversionStrategy(
            indicator_registry=registry,
            adx_max=100.0,  # disable ADX filter
            min_vwap_distance_pct=0.0,
        )
        candles = _make_oversold_candles(n=50)
        signals = s.generate_signals(candles)
        # With a strong selloff, RSI should be low enough
        if signals:
            assert signals[0].direction == DirectionType.LONG

    def test_overbought_candles_may_generate_short(self):
        registry = get_default_registry()
        s = MeanReversionStrategy(
            indicator_registry=registry,
            adx_max=100.0,
            min_vwap_distance_pct=0.0,
        )
        candles = _make_overbought_candles(n=50)
        signals = s.generate_signals(candles)
        if signals:
            assert signals[0].direction == DirectionType.SHORT

    def test_neutral_no_signal(self):
        registry = get_default_registry()
        s = MeanReversionStrategy(
            indicator_registry=registry,
            min_vwap_distance_pct=1.0,  # require big distance
        )
        candles = _make_neutral_candles(n=50)
        signals = s.generate_signals(candles)
        assert len(signals) == 0


class TestMeanReversionRun:
    def test_run_returns_result(self):
        registry = get_default_registry()
        s = MeanReversionStrategy(
            indicator_registry=registry,
            adx_max=100.0,
            min_vwap_distance_pct=0.0,
        )
        candles = _make_oversold_candles(n=50)
        result = s.run(candles, symbol="TATASTEEL", stock_id="TATA01")
        assert result.strategy_id == StrategyId.MEAN_REVERSION
        assert result.stocks_analyzed == 1
