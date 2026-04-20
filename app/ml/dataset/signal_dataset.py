"""Signal-level dataset builder for ML signal filtering.

Walks candles chronologically, fires strategies on expanding windows,
captures feature snapshot at each signal, and labels with realized
net return from a backtest-style exit simulation.

Output is one row per signal, ready for a binary classifier that
predicts: "given this strategy fired with these features, will the
trade be profitable after costs?"
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import TYPE_CHECKING

import pandas as pd
import structlog

from app.backtesting.engine import BacktestEngine, BacktestTrade
from app.features.registry import FeatureRegistry, get_default_registry

if TYPE_CHECKING:
    from app.domain.cost import CostModelConfig
    from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)

META_COLUMNS = (
    "timestamp",
    "stock_id",
    "symbol",
    "strategy_id",
    "direction",
    "entry_price",
    "exit_price",
    "exit_reason",
    "net_return_pct",
    "gross_return_pct",
    "label",
)


@dataclass
class SignalDatasetConfig:
    """Configuration for signal dataset construction."""

    quantity: int = 100
    max_open_trades: int = 1
    force_exit_time: time = time(15, 15)
    cost_config: CostModelConfig | None = None
    min_profit_pct: float = 0.0  # label=1 when net_return_pct > this


class SignalDatasetBuilder:
    """Build per-signal training rows from strategies + candles.

    Each signal becomes one row with:
      - feature snapshot at signal timestamp
      - realized trade outcome (net_return_pct after costs)
      - binary label (1 if profitable, else 0)
    """

    def __init__(
        self,
        strategies: list[BaseStrategy],
        feature_registry: FeatureRegistry | None = None,
        config: SignalDatasetConfig | None = None,
    ) -> None:
        if not strategies:
            raise ValueError("At least one strategy is required")
        self._strategies = strategies
        self._registry = feature_registry or get_default_registry()
        self._config = config or SignalDatasetConfig()

    def build(
        self,
        candles: pd.DataFrame,
        symbol: str = "BACKTEST",
        stock_id: str = "",
    ) -> pd.DataFrame:
        """Build per-signal rows for a single symbol's candles."""
        if candles.empty:
            return pd.DataFrame()

        if "timestamp" not in candles.columns:
            raise ValueError("candles must have a 'timestamp' column")

        features = self._registry.compute_all(candles)
        feature_cols = [c for c in features.columns if c not in candles.columns]

        rows: list[dict[str, object]] = []
        for strategy in self._strategies:
            engine = BacktestEngine(
                strategy,
                quantity=self._config.quantity,
                max_open_trades=self._config.max_open_trades,
                force_exit_time=self._config.force_exit_time,
            )
            metrics = engine.run(candles, symbol=symbol, stock_id=stock_id)
            for trade in metrics.trades:
                row = self._build_row(
                    trade=trade,
                    features=features,
                    feature_cols=feature_cols,
                    symbol=symbol,
                    stock_id=stock_id,
                )
                if row is not None:
                    rows.append(row)

        if not rows:
            logger.info("no_signals_produced", symbol=symbol)
            return pd.DataFrame(columns=[*META_COLUMNS, *feature_cols])

        df = pd.DataFrame(rows)
        ordered = [c for c in META_COLUMNS if c in df.columns]
        ordered.extend(c for c in df.columns if c not in ordered)
        return df[ordered]

    def build_from_multiple(
        self, candles_by_symbol: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """Build combined dataset across multiple symbols."""
        dfs = [
            self.build(candles, symbol=sym, stock_id=sym)
            for sym, candles in candles_by_symbol.items()
            if not candles.empty
        ]
        non_empty = [df for df in dfs if not df.empty]
        if not non_empty:
            return pd.DataFrame()
        return pd.concat(non_empty, ignore_index=True)

    def _build_row(
        self,
        trade: BacktestTrade,
        features: pd.DataFrame,
        feature_cols: list[str],
        symbol: str,
        stock_id: str,
    ) -> dict[str, object] | None:
        """Snapshot features at entry and attach realized outcome."""
        entry_ts = pd.Timestamp(trade.entry_time)
        match = features.index[features["timestamp"] == entry_ts]
        if len(match) == 0:
            return None
        idx = match[0]
        snapshot = features.loc[idx, feature_cols].to_dict()

        label = int(trade.net_return_pct > self._config.min_profit_pct)

        row: dict[str, object] = {
            "timestamp": entry_ts,
            "stock_id": stock_id,
            "symbol": symbol,
            "strategy_id": trade.strategy_id,
            "direction": trade.direction.value,
            "entry_price": trade.entry_price,
            "exit_price": trade.exit_price,
            "exit_reason": trade.exit_reason,
            "net_return_pct": trade.net_return_pct,
            "gross_return_pct": trade.gross_return_pct,
            "label": label,
        }
        row.update(snapshot)
        return row
