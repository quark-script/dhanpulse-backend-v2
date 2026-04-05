"""Tests for the Opening Range Breakout (ORB) strategy."""

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from app.domain.enums import DirectionType, StrategyId
from app.domain.strategy import StrategyResult
from app.indicators.registry import get_default_registry
from app.strategies.orb import ORBStrategy


# ── Fixtures ─────────────────────────────────────────────────────────


def _make_session_candles(
    n: int = 50,
    base_price: float = 100.0,
    range_high_offset: float = 1.0,
    range_low_offset: float = -1.0,
    breakout: str | None = None,
    breakout_volume_mult: float = 2.0,
) -> pd.DataFrame:
    """Generate a day's worth of 5-min candles with controllable opening range.

    Args:
        n: Total candles
        base_price: Center price during opening range
        range_high_offset: How far above base the range high is
        range_low_offset: How far below base the range low is (negative)
        breakout: "long", "short", or None (stays inside range)
        breakout_volume_mult: Volume multiplier on breakout candle
    """
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]

    range_high = base_price + range_high_offset
    range_low = base_price + range_low_offset
    avg_vol = 10000

    opens, highs, lows, closes, volumes = [], [], [], [], []

    # First 3 candles form the 15-min opening range
    for i in range(min(3, n)):
        o = base_price + np.random.uniform(-0.3, 0.3)
        c = base_price + np.random.uniform(-0.3, 0.3)
        h = max(o, c) + np.random.uniform(0, abs(range_high_offset))
        l = min(o, c) - np.random.uniform(0, abs(range_low_offset))
        # Ensure range bounds are reached
        if i == 0:
            h = max(h, range_high)
        if i == 1:
            l = min(l, range_low)
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        volumes.append(avg_vol + np.random.randint(-2000, 2000))

    # Remaining candles
    for i in range(3, n):
        noise = np.random.uniform(-0.2, 0.2)
        vol = avg_vol + np.random.randint(-2000, 2000)

        if breakout == "long" and i == n - 1:
            # Last candle breaks above range high
            c = range_high + 0.5
            o = range_high + 0.1
            h = c + 0.2
            l = range_high - 0.1
            vol = int(avg_vol * breakout_volume_mult)
        elif breakout == "short" and i == n - 1:
            c = range_low - 0.5
            o = range_low - 0.1
            h = range_low + 0.1
            l = c - 0.2
            vol = int(avg_vol * breakout_volume_mult)
        else:
            # Stay inside range
            c = base_price + noise
            o = base_price + noise + np.random.uniform(-0.1, 0.1)
            h = max(o, c) + np.random.uniform(0, 0.3)
            l = min(o, c) - np.random.uniform(0, 0.3)

        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        volumes.append(vol)

    return pd.DataFrame({
        "timestamp": timestamps[:n],
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    })


# ── Opening range computation ────────────────────────────────────────


class TestOpeningRange:
    def test_15min_range_uses_first_3_candles(self):
        strategy = ORBStrategy(range_minutes=15)
        candles = _make_session_candles(n=20, range_high_offset=1.5, range_low_offset=-1.0)
        high, low = strategy._compute_opening_range(candles)
        # Range should span the first 3 candles
        first_3 = candles.iloc[:3]
        assert high == first_3["high"].max()
        assert low == first_3["low"].min()

    def test_5min_range_uses_first_candle(self):
        strategy = ORBStrategy(range_minutes=5)
        candles = _make_session_candles(n=20)
        high, low = strategy._compute_opening_range(candles)
        assert high == candles.iloc[0]["high"]
        assert low == candles.iloc[0]["low"]

    def test_30min_range_uses_first_6_candles(self):
        strategy = ORBStrategy(range_minutes=30)
        candles = _make_session_candles(n=20)
        high, low = strategy._compute_opening_range(candles)
        first_6 = candles.iloc[:6]
        assert high == first_6["high"].max()
        assert low == first_6["low"].min()

    def test_insufficient_candles_returns_none(self):
        strategy = ORBStrategy(range_minutes=15)
        candles = _make_session_candles(n=3)  # exactly range count, no post-range
        high, low = strategy._compute_opening_range(candles)
        assert high is None
        assert low is None


# ── Breakout detection ───────────────────────────────────────────────


class TestBreakoutDetection:
    def test_long_breakout_detected(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            use_vwap_filter=False,
        )
        candles = _make_session_candles(
            n=30, range_high_offset=0.5, range_low_offset=-0.5,
            breakout="long", breakout_volume_mult=2.0,
        )
        signals = strategy.generate_signals(candles)
        assert len(signals) == 1
        assert signals[0].direction == DirectionType.LONG
        assert signals[0].strategy_id == StrategyId.ORB

    def test_short_breakout_detected(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            use_vwap_filter=False,
        )
        candles = _make_session_candles(
            n=30, range_high_offset=0.5, range_low_offset=-0.5,
            breakout="short", breakout_volume_mult=2.0,
        )
        signals = strategy.generate_signals(candles)
        assert len(signals) == 1
        assert signals[0].direction == DirectionType.SHORT

    def test_no_breakout_no_signal(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            use_vwap_filter=False,
        )
        candles = _make_session_candles(n=30, breakout=None)
        signals = strategy.generate_signals(candles)
        assert len(signals) == 0

    def test_low_volume_breakout_filtered(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            volume_factor=3.0,  # high threshold
            use_vwap_filter=False,
        )
        candles = _make_session_candles(
            n=30, breakout="long", breakout_volume_mult=1.0,  # not enough
        )
        signals = strategy.generate_signals(candles)
        assert len(signals) == 0


# ── Range filters ────────────────────────────────────────────────────


class TestRangeFilters:
    def test_tight_range_filtered(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            min_range_pct=1.0,  # require at least 1%
            use_vwap_filter=False,
        )
        # Range of only 0.5% (0.5/100)
        candles = _make_session_candles(
            n=30, base_price=100, range_high_offset=0.25,
            range_low_offset=-0.25, breakout="long",
        )
        signals = strategy.generate_signals(candles)
        assert len(signals) == 0

    def test_wide_range_filtered(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            max_range_pct=0.5,
            use_vwap_filter=False,
        )
        # Range of 2% (2/100)
        candles = _make_session_candles(
            n=30, base_price=100, range_high_offset=1.0,
            range_low_offset=-1.0, breakout="long",
        )
        signals = strategy.generate_signals(candles)
        assert len(signals) == 0


# ── Stop/target computation ──────────────────────────────────────────


class TestStopTarget:
    def test_long_stop_below_entry(self):
        strategy = ORBStrategy(use_vwap_filter=False)
        stop, target = strategy._compute_stops(
            direction=DirectionType.LONG,
            entry_price=101.5,
            range_high=101.0,
            range_low=99.0,
            atr_value=0.8,
        )
        assert stop < 101.5
        assert target > 101.5

    def test_short_stop_above_entry(self):
        strategy = ORBStrategy(use_vwap_filter=False)
        stop, target = strategy._compute_stops(
            direction=DirectionType.SHORT,
            entry_price=98.5,
            range_high=101.0,
            range_low=99.0,
            atr_value=0.8,
        )
        assert stop > 98.5
        assert target < 98.5

    def test_risk_reward_ratio(self):
        strategy = ORBStrategy(
            risk_reward=2.0,
            atr_multiplier=1.0,
            use_vwap_filter=False,
        )
        stop, target = strategy._compute_stops(
            direction=DirectionType.LONG,
            entry_price=102.0,
            range_high=101.0,
            range_low=99.0,
            atr_value=1.0,
        )
        stop_dist = 102.0 - stop
        target_dist = target - 102.0
        assert target_dist == pytest.approx(stop_dist * 2.0, abs=0.01)

    def test_no_atr_uses_default_stop(self):
        strategy = ORBStrategy(use_vwap_filter=False)
        stop, target = strategy._compute_stops(
            direction=DirectionType.LONG,
            entry_price=101.5,
            range_high=101.0,
            range_low=99.0,
            atr_value=None,
        )
        assert stop < 101.5
        assert target > 101.5


# ── Config ───────────────────────────────────────────────────────────


class TestORBConfig:
    def test_default_config(self):
        strategy = ORBStrategy()
        cfg = strategy.config
        assert cfg.strategy_id == StrategyId.ORB
        assert cfg.parameters["range_minutes"] == 15
        assert cfg.latest_entry == time(14, 0)

    def test_earliest_entry_after_range(self):
        strategy = ORBStrategy(range_minutes=15)
        assert strategy.config.earliest_entry == time(9, 30)

        strategy30 = ORBStrategy(range_minutes=30)
        assert strategy30.config.earliest_entry == time(9, 45)

    def test_required_indicators(self):
        strategy = ORBStrategy(use_vwap_filter=True)
        assert "atr_14" in strategy.required_indicators
        assert "vwap" in strategy.required_indicators

    def test_no_vwap_indicator_when_disabled(self):
        strategy = ORBStrategy(use_vwap_filter=False)
        assert "vwap" not in strategy.required_indicators
        assert "atr_14" in strategy.required_indicators


# ── Full run ─────────────────────────────────────────────────────────


class TestORBRun:
    def test_run_returns_strategy_result(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            use_vwap_filter=False,
        )
        candles = _make_session_candles(n=30, breakout="long")
        result = strategy.run(candles, symbol="RELIANCE", stock_id="REL01")
        assert isinstance(result, StrategyResult)
        assert result.strategy_id == StrategyId.ORB

    def test_signal_has_stop_and_target(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            use_vwap_filter=False,
        )
        candles = _make_session_candles(n=30, breakout="long")
        signals = strategy.generate_signals(candles)
        if signals:
            assert signals[0].stop_loss is not None
            assert signals[0].target_price is not None

    def test_conviction_is_positive(self):
        registry = get_default_registry()
        strategy = ORBStrategy(
            indicator_registry=registry,
            use_vwap_filter=False,
        )
        candles = _make_session_candles(n=30, breakout="long")
        signals = strategy.generate_signals(candles)
        if signals:
            assert signals[0].conviction > 0
