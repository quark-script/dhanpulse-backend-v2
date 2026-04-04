"""Tests for the dataset builder."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.dataset.builder import DatasetBuilder


def _make_candles(n: int = 100) -> pd.DataFrame:
    np.random.seed(42)
    close = np.cumsum(np.random.randn(n) * 0.5) + 100
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(1000, 50000, n)
    start = datetime(2026, 4, 2, 9, 15)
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


class TestDatasetBuilder:
    def test_build_returns_dataframe(self):
        candles = _make_candles()
        builder = DatasetBuilder()
        result = builder.build(candles)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_has_feature_columns(self):
        candles = _make_candles()
        result = DatasetBuilder().build(candles)
        assert "rsi_14" in result.columns
        assert "atr_14" in result.columns
        assert "rel_volume_20" in result.columns

    def test_has_target_columns(self):
        candles = _make_candles()
        result = DatasetBuilder().build(candles)
        assert "target_return_15m" in result.columns
        assert "target_direction_15m" in result.columns
        assert "target_return_5m" in result.columns

    def test_primary_horizon_no_nan(self):
        candles = _make_candles()
        result = DatasetBuilder(primary_horizon=15).build(candles)
        assert result["target_return_15m"].isna().sum() == 0

    def test_direction_values(self):
        candles = _make_candles()
        result = DatasetBuilder().build(candles)
        valid = set(result["target_direction_15m"].unique())
        assert valid.issubset({-1, 0, 1})

    def test_rows_dropped_for_insufficient_forward_data(self):
        candles = _make_candles(n=100)
        result = DatasetBuilder(primary_horizon=15).build(candles)
        # 15min / 5min interval = 3 candles ahead, so last 3 rows should be dropped
        assert len(result) <= len(candles) - 3

    def test_empty_candles(self):
        result = DatasetBuilder().build(pd.DataFrame())
        assert result.empty

    def test_build_from_multiple(self):
        candles_a = _make_candles(n=50)
        candles_b = _make_candles(n=50)
        result = DatasetBuilder().build_from_multiple(
            {"RELIANCE": candles_a, "TCS": candles_b}
        )
        assert "stock_id" in result.columns
        assert set(result["stock_id"].unique()) == {"RELIANCE", "TCS"}

    def test_parquet_roundtrip(self, tmp_path: Path):
        candles = _make_candles(n=50)
        builder = DatasetBuilder()
        df = builder.build(candles)
        path = str(tmp_path / "test_dataset.parquet")
        builder.export_parquet(df, path)
        loaded = builder.load_parquet(path)
        assert len(loaded) == len(df)
        assert list(loaded.columns) == list(df.columns)

    def test_custom_horizons(self):
        candles = _make_candles(n=50)
        builder = DatasetBuilder(horizons=[5, 10], primary_horizon=5)
        result = builder.build(candles)
        assert "target_return_5m" in result.columns
        assert "target_return_10m" in result.columns
        assert "target_return_15m" not in result.columns
