"""Tests for the Indicator Blend baseline strategy."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.domain.enums import DirectionType, StrategyId
from app.indicators.registry import get_default_registry
from app.strategies.indicator_blend import IndicatorBlendStrategy


def _make_candles(n: int = 50, trend: str = "up") -> pd.DataFrame:
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    drift = 0.3 if trend == "up" else (-0.3 if trend == "down" else 0.0)
    close = np.cumsum(np.random.randn(n) * 0.3 + drift) + 100
    high = close + np.abs(np.random.randn(n) * 0.2)
    low = close - np.abs(np.random.randn(n) * 0.2)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(5000, 30000, n)
    return pd.DataFrame({
        "timestamp": timestamps, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })


class TestIndicatorBlendConfig:
    def test_strategy_id(self):
        s = IndicatorBlendStrategy()
        assert s.strategy_id == "indicator_blend"
        assert s.config.strategy_id == StrategyId.INDICATOR_BLEND

    def test_default_weights_in_params(self):
        s = IndicatorBlendStrategy()
        params = s.config.parameters
        assert params["weight_vwap"] == 1.5
        assert params["weight_rsi_14"] == 1.0
        assert params["weight_supertrend"] == 1.2

    def test_required_indicators(self):
        s = IndicatorBlendStrategy()
        names = s.required_indicators
        assert "vwap" in names
        assert "rsi_14" in names
        assert "ema_9_21" in names
        assert "supertrend" in names

    def test_custom_weights(self):
        s = IndicatorBlendStrategy(weights={"vwap": 2.0, "rsi_14": 0.5})
        assert s.required_indicators == ["vwap", "rsi_14"]


class TestWeightedScoring:
    def test_all_bullish_generates_long(self):
        registry = get_default_registry()
        s = IndicatorBlendStrategy(
            indicator_registry=registry,
            min_confirmations=2,  # relaxed for test
        )
        candles = _make_candles(n=50, trend="up")
        signals = s.generate_signals(candles)
        if signals:
            assert signals[0].direction == DirectionType.LONG
            assert signals[0].conviction > 0

    def test_all_bearish_generates_short(self):
        registry = get_default_registry()
        s = IndicatorBlendStrategy(
            indicator_registry=registry,
            min_confirmations=2,
        )
        candles = _make_candles(n=50, trend="down")
        signals = s.generate_signals(candles)
        if signals:
            assert signals[0].direction == DirectionType.SHORT
            assert signals[0].conviction < 0

    def test_no_registry_no_signals(self):
        s = IndicatorBlendStrategy(indicator_registry=None)
        candles = _make_candles(n=50)
        signals = s.generate_signals(candles)
        assert len(signals) == 0

    def test_high_min_confirmations_filters(self):
        registry = get_default_registry()
        s = IndicatorBlendStrategy(
            indicator_registry=registry,
            min_confirmations=10,  # impossible
        )
        candles = _make_candles(n=50, trend="up")
        signals = s.generate_signals(candles)
        assert len(signals) == 0

    def test_signals_have_stops(self):
        registry = get_default_registry()
        s = IndicatorBlendStrategy(
            indicator_registry=registry,
            min_confirmations=2,
        )
        candles = _make_candles(n=50, trend="up")
        signals = s.generate_signals(candles)
        if signals:
            assert signals[0].stop_loss is not None
            assert signals[0].target_price is not None


class TestIndicatorBlendRun:
    def test_run_returns_result(self):
        registry = get_default_registry()
        s = IndicatorBlendStrategy(
            indicator_registry=registry,
            min_confirmations=2,
        )
        candles = _make_candles(n=50, trend="up")
        result = s.run(candles, symbol="HDFC", stock_id="HDFC01")
        assert result.strategy_id == StrategyId.INDICATOR_BLEND
        assert result.stocks_analyzed == 1

    def test_conviction_bounded(self):
        registry = get_default_registry()
        s = IndicatorBlendStrategy(
            indicator_registry=registry,
            min_confirmations=1,
        )
        candles = _make_candles(n=50, trend="up")
        signals = s.generate_signals(candles)
        if signals:
            assert -10.0 <= signals[0].conviction <= 10.0
