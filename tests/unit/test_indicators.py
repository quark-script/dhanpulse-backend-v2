"""Tests for technical indicators."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.indicators.adx import ADXIndicator
from app.indicators.atr import ATRIndicator
from app.indicators.bollinger import BollingerBands
from app.indicators.ema import EMACrossover
from app.indicators.macd import MACDIndicator
from app.indicators.registry import IndicatorRegistry, get_default_registry
from app.indicators.rsi import RSIIndicator
from app.indicators.stochastic import StochasticIndicator
from app.indicators.supertrend import SupertrendIndicator
from app.indicators.vwap import VWAPIndicator


def _make_candles(n: int = 100) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    close = np.cumsum(np.random.randn(n) * 0.5) + 100
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    # Ensure OHLC relationships hold
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(1000, 50000, n)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


class TestRSI:
    def test_compute_returns_series(self):
        candles = _make_candles()
        ind = RSIIndicator(period=14)
        result = ind.compute(candles)
        assert isinstance(result, pd.Series)
        assert result.name == "rsi_14"
        assert len(result) == len(candles)
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_signal_in_range(self):
        candles = _make_candles()
        signal = RSIIndicator().get_signal(candles)
        assert -1.0 <= signal <= 1.0

    def test_custom_period(self):
        ind = RSIIndicator(period=7)
        assert ind.name == "rsi_7"


class TestEMACrossover:
    def test_compute_returns_dataframe(self):
        candles = _make_candles()
        ind = EMACrossover(fast=9, slow=21)
        result = ind.compute(candles)
        assert isinstance(result, pd.DataFrame)
        assert "ema_9" in result.columns
        assert "ema_21" in result.columns

    def test_signal_in_range(self):
        signal = EMACrossover().get_signal(_make_candles())
        assert -1.0 <= signal <= 1.0


class TestVWAP:
    def test_compute_returns_series(self):
        candles = _make_candles()
        result = VWAPIndicator().compute(candles)
        assert isinstance(result, pd.Series)
        assert result.name == "vwap"

    def test_signal_in_range(self):
        signal = VWAPIndicator().get_signal(_make_candles())
        assert -1.0 <= signal <= 1.0

    @staticmethod
    def _two_day_candles(tz=None):
        # Day 1 trades near 100, day 2 gaps to 200. A session-anchored VWAP
        # must reset on day 2; a cumulative one would drag day 1's prices in.
        ts = list(pd.date_range("2025-01-02 09:15", periods=5, freq="5min", tz=tz))
        ts += list(pd.date_range("2025-01-03 09:15", periods=5, freq="5min", tz=tz))
        px = [100.0] * 5 + [200.0] * 5
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": 1000,
            }
        )

    def test_resets_each_trading_day(self):
        vwap = VWAPIndicator().compute(self._two_day_candles())
        # First bar of day 2: VWAP == that bar's typical price, untouched by day 1.
        assert vwap.iloc[5] == pytest.approx(200.0)
        assert vwap.iloc[-1] == pytest.approx(200.0)
        assert vwap.iloc[4] == pytest.approx(100.0)

    def test_resets_by_ist_day_for_utc_timestamps(self):
        # DB candles are tz-aware UTC; day boundaries are IST trading days.
        candles = self._two_day_candles(tz="UTC")
        # Shift so bars sit at NSE hours in UTC (03:45+), same IST date.
        vwap = VWAPIndicator().compute(candles)
        assert vwap.iloc[5] == pytest.approx(200.0)

    def test_resets_with_datetimeindex_frame(self):
        # The live loop's aggregated frame has a DatetimeIndex, no timestamp col.
        candles = self._two_day_candles().set_index("timestamp")
        vwap = VWAPIndicator().compute(candles)
        assert vwap.iloc[5] == pytest.approx(200.0)

    def test_no_dates_falls_back_to_cumulative(self):
        candles = self._two_day_candles().drop(columns=["timestamp"]).reset_index(drop=True)
        vwap = VWAPIndicator().compute(candles)
        # No date information: whole frame is one session (legacy behavior).
        assert vwap.iloc[-1] == pytest.approx(150.0)


class TestMACD:
    def test_compute_returns_dataframe(self):
        candles = _make_candles()
        result = MACDIndicator().compute(candles)
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"macd", "macd_signal", "macd_hist"}

    def test_signal_is_binary(self):
        signal = MACDIndicator().get_signal(_make_candles())
        assert signal in (-1.0, 0.0, 1.0)


class TestBollingerBands:
    def test_compute_returns_dataframe(self):
        candles = _make_candles()
        result = BollingerBands().compute(candles)
        assert isinstance(result, pd.DataFrame)
        expected = {"bb_lower", "bb_mid", "bb_upper", "bb_width", "bb_pct"}
        assert set(result.columns) == expected

    def test_signal_in_range(self):
        signal = BollingerBands().get_signal(_make_candles())
        assert -1.0 <= signal <= 1.0


class TestADX:
    def test_compute_returns_dataframe(self):
        candles = _make_candles()
        result = ADXIndicator().compute(candles)
        assert isinstance(result, pd.DataFrame)
        assert "adx_14" in result.columns
        assert "di_plus" in result.columns
        assert "di_minus" in result.columns

    def test_signal_in_range(self):
        signal = ADXIndicator().get_signal(_make_candles())
        assert signal in (-1.0, 0.0, 1.0)


class TestSupertrend:
    def test_compute_returns_dataframe(self):
        candles = _make_candles()
        result = SupertrendIndicator().compute(candles)
        assert isinstance(result, pd.DataFrame)
        assert "supertrend" in result.columns
        assert "supertrend_dir" in result.columns

    def test_signal_is_binary(self):
        signal = SupertrendIndicator().get_signal(_make_candles())
        assert signal in (-1.0, 1.0, 0.0)


class TestATR:
    def test_compute_returns_series(self):
        candles = _make_candles()
        result = ATRIndicator().compute(candles)
        assert isinstance(result, pd.Series)
        assert result.name == "atr_14"
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_signal_always_zero(self):
        assert ATRIndicator().get_signal(_make_candles()) == 0.0


class TestStochastic:
    def test_compute_returns_dataframe(self):
        candles = _make_candles()
        result = StochasticIndicator().compute(candles)
        assert isinstance(result, pd.DataFrame)
        assert "stoch_k" in result.columns
        assert "stoch_d" in result.columns

    def test_signal_in_range(self):
        signal = StochasticIndicator().get_signal(_make_candles())
        assert -1.0 <= signal <= 1.0


class TestIndicatorRegistry:
    def test_default_registry_has_all_indicators(self):
        registry = get_default_registry()
        names = registry.names()
        assert len(names) == 10
        assert "rsi_14" in names
        assert "vwap" in names
        assert "macd" in names
        assert "atr_14" in names

    def test_compute_all_returns_combined_dataframe(self):
        registry = get_default_registry()
        candles = _make_candles()
        result = registry.compute_all(candles)
        assert isinstance(result, pd.DataFrame)
        # Should have columns from all indicators
        assert "rsi_14" in result.columns
        assert "ema_9" in result.columns
        assert "vwap" in result.columns
        assert "macd" in result.columns
        assert "bb_lower" in result.columns
        assert "adx_14" in result.columns
        assert "supertrend" in result.columns
        assert "atr_14" in result.columns
        assert "stoch_k" in result.columns

    def test_get_all_signals(self):
        registry = get_default_registry()
        candles = _make_candles()
        signals = registry.get_all_signals(candles)
        assert len(signals) == 10
        for name, val in signals.items():
            assert -1.0 <= val <= 1.0, f"{name} signal {val} out of range"

    def test_get_unknown_indicator_raises(self):
        registry = IndicatorRegistry()
        with pytest.raises(KeyError):
            registry.get("nonexistent")

    def test_register_and_get(self):
        registry = IndicatorRegistry()
        ind = RSIIndicator(period=7)
        registry.register(ind)
        assert registry.get("rsi_7") is ind

    def test_insufficient_data_no_crash(self):
        """Indicators should not crash on very short data."""
        candles = _make_candles(5)
        registry = get_default_registry()
        result = registry.compute_all(candles)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5
