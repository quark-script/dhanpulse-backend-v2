"""Tests for the walk-forward splitter."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from app.ml.dataset.splitter import WalkForwardSplitter


def _make_daily_data(days: int = 365) -> pd.DataFrame:
    """Generate daily data spanning multiple months."""
    start = datetime(2025, 1, 1)
    timestamps = [start + timedelta(days=i) for i in range(days)]
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "value": range(days),
        }
    )


class TestWalkForwardSplitter:
    def test_basic_split(self):
        df = _make_daily_data(365)
        splitter = WalkForwardSplitter(
            train_days=90, val_days=30, purge_days=1
        )
        splits = splitter.split(df)
        assert len(splits) > 0

    def test_no_temporal_leakage(self):
        """Validation dates must always be after training dates."""
        df = _make_daily_data(365)
        splitter = WalkForwardSplitter(
            train_days=90, val_days=30, purge_days=1
        )
        ts = pd.to_datetime(df["timestamp"])
        for train_idx, val_idx in splitter.split(df):
            train_max = ts.iloc[max(train_idx)]
            val_min = ts.iloc[min(val_idx)]
            assert val_min > train_max, "Validation data must come after training"

    def test_purge_gap_enforced(self):
        """There should be at least purge_days gap between train end and val start."""
        df = _make_daily_data(365)
        purge_days = 3
        splitter = WalkForwardSplitter(
            train_days=90, val_days=30, purge_days=purge_days
        )
        ts = pd.to_datetime(df["timestamp"])
        for train_idx, val_idx in splitter.split(df):
            train_max = ts.iloc[max(train_idx)]
            val_min = ts.iloc[min(val_idx)]
            gap = (val_min - train_max).days
            assert gap >= purge_days, f"Gap {gap} < purge {purge_days}"

    def test_correct_number_of_splits(self):
        """With 365 days, 90+30 train+val, step=30, expect ~8 splits."""
        df = _make_daily_data(365)
        splitter = WalkForwardSplitter(
            train_days=90, val_days=30, purge_days=1, step_days=30
        )
        splits = splitter.split(df)
        # (365 - 90 - 1 - 30) / 30 ≈ 8
        assert 6 <= len(splits) <= 10

    def test_insufficient_data(self):
        """Very short data should produce no splits."""
        df = _make_daily_data(30)
        splitter = WalkForwardSplitter(train_days=90, val_days=30)
        splits = splitter.split(df)
        assert len(splits) == 0

    def test_summary_returns_info(self):
        df = _make_daily_data(365)
        splitter = WalkForwardSplitter(train_days=90, val_days=30)
        info = splitter.summary(df)
        assert len(info) > 0
        first = info[0]
        assert "fold" in first
        assert "train_start" in first
        assert "train_size" in first
        assert "val_size" in first

    def test_missing_timestamp_column_raises(self):
        df = pd.DataFrame({"value": [1, 2, 3]})
        splitter = WalkForwardSplitter()
        with pytest.raises(ValueError, match="not found"):
            splitter.split(df)

    def test_non_overlapping_validation(self):
        """With step_days == val_days, validation windows should not overlap."""
        df = _make_daily_data(365)
        splitter = WalkForwardSplitter(
            train_days=90, val_days=30, purge_days=1, step_days=30
        )
        ts = pd.to_datetime(df["timestamp"])
        splits = splitter.split(df)
        for i in range(len(splits) - 1):
            _, val_idx_a = splits[i]
            _, val_idx_b = splits[i + 1]
            val_end_a = ts.iloc[max(val_idx_a)]
            val_start_b = ts.iloc[min(val_idx_b)]
            assert val_start_b >= val_end_a, "Validation windows should not overlap"
