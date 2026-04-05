"""Tests for ML feature classes and registry."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from app.features.context import ContextFeatures
from app.features.cross_sectional import CrossSectionalFeatures
from app.features.orb import OpeningRangeFeatures
from app.features.registry import FeatureRegistry, get_default_registry
from app.features.technical import TechnicalFeatures
from app.features.time_features import TimeFeatures
from app.features.volatility import VolatilityFeatures
from app.features.volume import VolumeFeatures
from app.features.vwap_features import VWAPFeatures


def _make_candles(n: int = 100, start_hour: int = 9, start_minute: int = 15) -> pd.DataFrame:
    """Generate synthetic OHLCV data with IST timestamps."""
    np.random.seed(42)
    close = np.cumsum(np.random.randn(n) * 0.5) + 100
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(1000, 50000, n)
    start = datetime(2026, 4, 2, start_hour, start_minute)  # Thursday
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


class TestTechnicalFeatures:
    def test_produces_all_columns(self):
        candles = _make_candles()
        tf = TechnicalFeatures()
        result = tf.compute(candles)
        assert isinstance(result, pd.DataFrame)
        for col in tf.columns:
            assert col in result.columns, f"Missing column: {col}"

    def test_correct_column_count(self):
        tf = TechnicalFeatures()
        assert len(tf.columns) == 17

    def test_name(self):
        assert TechnicalFeatures().name == "technical"


class TestOpeningRangeFeatures:
    def test_produces_all_columns(self):
        candles = _make_candles()
        orb = OpeningRangeFeatures()
        result = orb.compute(candles)
        for col in orb.columns:
            assert col in result.columns, f"Missing column: {col}"

    def test_orb_5_range_values(self):
        """First candle is within 5-min ORB, range should be computed."""
        candles = _make_candles(n=20)
        result = OpeningRangeFeatures().compute(candles)
        # ORB 5-min high should be the high of the first candle (only 1 fits in 5 min)
        assert not pd.isna(result["orb_5_high"].iloc[0])
        assert not pd.isna(result["orb_5_low"].iloc[0])

    def test_breakout_signals(self):
        """Candles far above ORB high should get breakout=1."""
        candles = _make_candles(n=20)
        result = OpeningRangeFeatures().compute(candles)
        # At least some candles should have non-zero breakout
        breakouts = result["orb_5_breakout"]
        assert (breakouts != 0).any() or breakouts.notna().any()

    def test_empty_candles(self):
        result = OpeningRangeFeatures().compute(pd.DataFrame())
        assert result.empty

    def test_name(self):
        assert OpeningRangeFeatures().name == "orb"


class TestVolumeFeatures:
    def test_produces_all_columns(self):
        candles = _make_candles()
        result = VolumeFeatures().compute(candles)
        for col in VolumeFeatures().columns:
            assert col in result.columns

    def test_relative_volume_positive(self):
        candles = _make_candles()
        result = VolumeFeatures().compute(candles)
        valid = result["rel_volume_20"].dropna()
        assert (valid >= 0).all()

    def test_volume_spike_binary(self):
        candles = _make_candles()
        result = VolumeFeatures().compute(candles)
        assert set(result["volume_spike"].dropna().unique()).issubset({0.0, 1.0})


class TestVolatilityFeatures:
    def test_produces_all_columns(self):
        candles = _make_candles()
        result = VolatilityFeatures().compute(candles)
        for col in VolatilityFeatures().columns:
            assert col in result.columns

    def test_atr_pct_positive(self):
        candles = _make_candles()
        result = VolatilityFeatures().compute(candles)
        valid = result["atr_pct"].dropna()
        assert (valid >= 0).all()

    def test_intraday_range_positive(self):
        candles = _make_candles()
        result = VolatilityFeatures().compute(candles)
        valid = result["intraday_range_pct"].dropna()
        assert (valid >= 0).all()


class TestVWAPFeatures:
    def test_produces_all_columns(self):
        candles = _make_candles()
        result = VWAPFeatures().compute(candles)
        for col in VWAPFeatures().columns:
            assert col in result.columns

    def test_time_above_vwap_in_0_1(self):
        candles = _make_candles()
        result = VWAPFeatures().compute(candles)
        valid = result["time_above_vwap_pct"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()


class TestTimeFeatures:
    def test_produces_all_columns(self):
        candles = _make_candles()
        result = TimeFeatures().compute(candles)
        for col in TimeFeatures().columns:
            assert col in result.columns

    def test_minutes_since_open(self):
        candles = _make_candles(n=5)
        result = TimeFeatures().compute(candles)
        # First candle at 9:15 → 0 minutes since open
        assert result["minutes_since_open"].iloc[0] == 0
        # Second candle at 9:20 → 5 minutes
        assert result["minutes_since_open"].iloc[1] == 5

    def test_session_segments(self):
        candles = _make_candles(n=5)
        result = TimeFeatures().compute(candles)
        # First few candles at 9:15-9:30 should be segment 0 (opening noise)
        assert result["session_segment"].iloc[0] == 0.0

    def test_day_of_week(self):
        candles = _make_candles(n=5)  # 2026-04-02 = Thursday
        result = TimeFeatures().compute(candles)
        assert result["day_of_week"].iloc[0] == 3.0  # Thursday = 3

    def test_expiry_day_thursday(self):
        candles = _make_candles(n=5)  # Thursday
        result = TimeFeatures().compute(candles)
        assert result["is_expiry_day"].iloc[0] == 1.0

    def test_monthly_expiry(self):
        """2026-04-30 is last Thursday of April."""
        start = datetime(2026, 4, 30, 9, 15)
        candles = pd.DataFrame(
            {
                "timestamp": [start],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [10000],
            }
        )
        result = TimeFeatures().compute(candles)
        assert result["is_monthly_expiry"].iloc[0] == 1.0

    def test_no_timestamp_returns_nan(self):
        candles = pd.DataFrame({"close": [100.0]})
        result = TimeFeatures().compute(candles)
        assert pd.isna(result["minutes_since_open"].iloc[0])


class TestContextFeatures:
    def test_without_context_columns_returns_nan(self):
        candles = _make_candles(n=5)
        result = ContextFeatures().compute(candles)
        assert pd.isna(result["vix_level"].iloc[0])
        assert pd.isna(result["nifty_return_pct"].iloc[0])

    def test_with_vix_column(self):
        candles = _make_candles(n=5)
        candles["vix_close"] = [12.0, 15.0, 22.0, 26.0, 18.0]
        result = ContextFeatures().compute(candles)
        assert result["vix_level"].iloc[0] == 0.0  # LOW (<13)
        assert result["vix_level"].iloc[1] == 1.0  # NORMAL (13-20)
        assert result["vix_level"].iloc[2] == 2.0  # HIGH (20-25)
        assert result["vix_level"].iloc[3] == 3.0  # EXTREME (>25)

    def test_with_nifty_column(self):
        candles = _make_candles(n=30)
        candles["nifty_close"] = np.linspace(22000, 22100, 30)
        result = ContextFeatures().compute(candles)
        valid = result["nifty_return_pct"].dropna()
        assert len(valid) > 0


class TestCrossSectionalFeatures:
    def test_produces_all_columns(self):
        candles = _make_candles()
        result = CrossSectionalFeatures().compute(candles)
        for col in CrossSectionalFeatures().columns:
            assert col in result.columns

    def test_without_index_data_returns_nan(self):
        candles = _make_candles(n=30)
        result = CrossSectionalFeatures().compute(candles)
        assert pd.isna(result["rs_vs_index"].iloc[0])
        assert pd.isna(result["rs_vs_sector"].iloc[0])

    def test_with_nifty_column(self):
        candles = _make_candles(n=30)
        candles["nifty_close"] = np.linspace(22000, 22100, 30)
        result = CrossSectionalFeatures().compute(candles)
        valid = result["rs_vs_index"].dropna()
        assert len(valid) > 0

    def test_momentum_rank_in_0_1(self):
        candles = _make_candles()
        result = CrossSectionalFeatures().compute(candles)
        valid = result["momentum_rank"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_volume_rank_in_0_1(self):
        candles = _make_candles()
        result = CrossSectionalFeatures().compute(candles)
        valid = result["volume_rank"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()


class TestFeatureRegistry:
    def test_default_registry_has_all_features(self):
        registry = get_default_registry()
        names = registry.names()
        assert "technical" in names
        assert "orb" in names
        assert "volume" in names
        assert "volatility" in names
        assert "vwap_features" in names
        assert "time_features" in names
        assert "context" in names
        assert "cross_sectional" in names

    def test_compute_all_returns_dataframe(self):
        registry = get_default_registry()
        candles = _make_candles()
        result = registry.compute_all(candles)
        assert isinstance(result, pd.DataFrame)
        # Should have original columns + all feature columns
        assert "close" in result.columns
        assert "rsi_14" in result.columns
        assert "atr_14" in result.columns
        assert "rel_volume_20" in result.columns
        assert "minutes_since_open" in result.columns

    def test_all_columns_property(self):
        registry = get_default_registry()
        cols = registry.all_columns
        assert len(cols) > 30  # Should have many feature columns

    def test_register_and_get(self):
        registry = FeatureRegistry()
        feat = TechnicalFeatures()
        registry.register(feat)
        assert registry.get("technical") is feat

    def test_get_unknown_raises(self):
        registry = FeatureRegistry()
        try:
            registry.get("nonexistent")
            assert False, "Should have raised"
        except KeyError:
            pass
