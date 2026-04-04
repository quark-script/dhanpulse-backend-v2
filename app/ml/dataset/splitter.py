"""Walk-forward splitter — time-based train/val splits with purge gap.

Generates chronological train/validation splits for financial time series:
    |--- Train (90 days) ---|- purge -|--- Val (30 days) ---|
                     |--- Train (90 days) ---|- purge -|--- Val (30 days) ---|

Never uses random splits. Always respects temporal ordering.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd


class WalkForwardSplitter:
    """Walk-forward cross-validation splitter for time series."""

    def __init__(
        self,
        train_days: int = 90,
        val_days: int = 30,
        purge_days: int = 1,
        step_days: int | None = None,
    ) -> None:
        self._train_days = train_days
        self._val_days = val_days
        self._purge_days = purge_days
        self._step_days = step_days or val_days

    def split(
        self, df: pd.DataFrame, timestamp_col: str = "timestamp"
    ) -> list[tuple[list[int], list[int]]]:
        """Generate (train_indices, val_indices) tuples.

        Args:
            df: DataFrame with a timestamp column.
            timestamp_col: Name of the timestamp column.

        Returns:
            List of (train_idx, val_idx) where each is a list of integer positions.
        """
        if timestamp_col not in df.columns:
            raise ValueError(f"Column '{timestamp_col}' not found in DataFrame")

        ts = pd.to_datetime(df[timestamp_col])
        min_date = ts.min()
        max_date = ts.max()

        train_td = timedelta(days=self._train_days)
        val_td = timedelta(days=self._val_days)
        purge_td = timedelta(days=self._purge_days)
        step_td = timedelta(days=self._step_days)

        splits: list[tuple[list[int], list[int]]] = []
        train_start = min_date

        while True:
            train_end = train_start + train_td
            val_start = train_end + purge_td
            val_end = val_start + val_td

            if val_end > max_date:
                break

            train_mask = (ts >= train_start) & (ts < train_end)
            val_mask = (ts >= val_start) & (ts < val_end)

            train_idx = df.index[train_mask].tolist()
            val_idx = df.index[val_mask].tolist()

            if len(train_idx) > 0 and len(val_idx) > 0:
                splits.append((train_idx, val_idx))

            train_start += step_td

        return splits

    def summary(
        self, df: pd.DataFrame, timestamp_col: str = "timestamp"
    ) -> list[dict[str, object]]:
        """Return human-readable split info."""
        ts = pd.to_datetime(df[timestamp_col])
        splits = self.split(df, timestamp_col)
        info: list[dict[str, object]] = []
        for i, (train_idx, val_idx) in enumerate(splits):
            info.append(
                {
                    "fold": i + 1,
                    "train_start": str(ts.iloc[train_idx[0]].date()),
                    "train_end": str(ts.iloc[train_idx[-1]].date()),
                    "train_size": len(train_idx),
                    "val_start": str(ts.iloc[val_idx[0]].date()),
                    "val_end": str(ts.iloc[val_idx[-1]].date()),
                    "val_size": len(val_idx),
                }
            )
        return info
