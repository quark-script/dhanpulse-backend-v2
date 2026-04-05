"""Strategy protocol — signal generation interface."""

from typing import Protocol

import pandas as pd

from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig, StrategyResult


class IStrategy(Protocol):
    """Protocol for all trading strategies.

    Strategies receive candle data and optional pre-computed features,
    and return a list of trading signals. Each strategy declares its
    configuration (timeframe, warmup, risk defaults) and required features.
    """

    @property
    def config(self) -> StrategyConfig: ...

    @property
    def strategy_id(self) -> str: ...

    @property
    def required_indicators(self) -> list[str]:
        """Indicator names this strategy needs (e.g. ['vwap', 'atr_14'])."""
        ...

    @property
    def required_features(self) -> list[str]:
        """ML feature names this strategy needs (empty if rule-based only)."""
        ...

    def generate_signals(
        self, candles: pd.DataFrame, features: pd.DataFrame | None = None
    ) -> list[Signal]:
        """Generate trading signals from candle data.

        Args:
            candles: OHLCV DataFrame with columns [open, high, low, close, volume].
                     Must have at least `config.warmup_candles` rows.
            features: Optional pre-computed feature DataFrame (same index as candles).

        Returns:
            List of Signal objects. May be empty if no setups found.
        """
        ...

    def validate_candles(self, candles: pd.DataFrame) -> bool:
        """Check if candle data meets minimum requirements."""
        ...

    def run(
        self,
        candles: pd.DataFrame,
        features: pd.DataFrame | None = None,
        symbol: str = "",
        stock_id: str = "",
    ) -> StrategyResult:
        """Full strategy execution: validate, generate, wrap in StrategyResult."""
        ...
