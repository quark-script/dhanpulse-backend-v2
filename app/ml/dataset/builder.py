"""Dataset builder — candles → features → labels → ML-ready DataFrame.

Builds supervised learning datasets by:
1. Computing all features from the feature registry
2. Computing forward-looking labels (net return at each horizon)
3. Combining into a single DataFrame ready for training
"""

from __future__ import annotations

import pandas as pd

from app.domain.cost import CostModelConfig
from app.features.registry import FeatureRegistry, get_default_registry
from app.labels.cost_model import calculate_trade_cost
from app.labels.label_generator import HORIZONS, MIN_MOVE_PCT

DEFAULT_QUANTITY = 100


class DatasetBuilder:
    """Build ML-ready datasets from candle data."""

    def __init__(
        self,
        feature_registry: FeatureRegistry | None = None,
        horizons: list[int] | None = None,
        primary_horizon: int = 15,
        interval_minutes: int = 5,
        cost_config: CostModelConfig | None = None,
        quantity: int = DEFAULT_QUANTITY,
    ) -> None:
        self._registry = feature_registry or get_default_registry()
        self._horizons = horizons or HORIZONS
        self._primary_horizon = primary_horizon
        self._interval = interval_minutes
        self._cost_config = cost_config
        self._quantity = quantity

    def build(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Full pipeline: candles → features + labels → ML-ready DataFrame.

        Args:
            candles: DataFrame with columns [timestamp, open, high, low, close, volume].
                     Optionally includes stock_id, vix_close, nifty_close.

        Returns:
            DataFrame with feature columns + target columns + metadata.
            Rows with insufficient forward data for labels are dropped.
        """
        if candles.empty:
            return pd.DataFrame()

        # Step 1: Compute features
        featured = self._registry.compute_all(candles)

        # Step 2: Compute forward-looking labels for each horizon
        cost = calculate_trade_cost(
            candles["close"].median(), self._quantity, self._cost_config
        )
        cost_pct = cost.total_pct

        for horizon in self._horizons:
            candles_ahead = horizon // self._interval
            if candles_ahead < 1:
                continue

            # Forward return: (future_close - current_close) / current_close * 100
            future_close = candles["close"].shift(-candles_ahead)
            gross_return = (
                (future_close - candles["close"]) / candles["close"] * 100
            )
            net_return = gross_return - cost_pct

            featured[f"target_return_{horizon}m"] = net_return

            # Direction: 1=UP, 0=FLAT, -1=DOWN (cost-adjusted)
            direction = pd.Series(0, index=candles.index)
            direction[net_return >= MIN_MOVE_PCT] = 1
            direction[net_return <= -MIN_MOVE_PCT] = -1
            featured[f"target_direction_{horizon}m"] = direction

        # Drop rows where primary horizon target is NaN
        primary_col = f"target_return_{self._primary_horizon}m"
        if primary_col in featured.columns:
            featured = featured.dropna(subset=[primary_col])

        return featured.reset_index(drop=True)

    def build_from_multiple(
        self, candles_by_stock: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """Build dataset from multiple stocks, concatenated.

        Args:
            candles_by_stock: Mapping of stock_id/symbol → candle DataFrame.

        Returns:
            Combined DataFrame with a stock_id column.
        """
        dfs: list[pd.DataFrame] = []
        for stock_id, candles in candles_by_stock.items():
            df = self.build(candles)
            if not df.empty:
                df["stock_id"] = stock_id
                dfs.append(df)
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

    @staticmethod
    def export_parquet(df: pd.DataFrame, path: str) -> None:
        """Export dataset to parquet file."""
        df.to_parquet(path, index=False, engine="pyarrow")

    @staticmethod
    def load_parquet(path: str) -> pd.DataFrame:
        """Load dataset from parquet file."""
        return pd.read_parquet(path, engine="pyarrow")
