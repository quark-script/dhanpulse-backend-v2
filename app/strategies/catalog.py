"""Strategy catalog — register, discover, and run strategies."""

import pandas as pd
import structlog

from app.domain.enums import StrategyId
from app.domain.strategy import StrategyConfig, StrategyResult
from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)


class StrategyCatalog:
    """Registry for strategy instances.

    Supports registration, lookup, listing, and batch execution.
    """

    def __init__(self) -> None:
        self._strategies: dict[str, BaseStrategy] = {}

    def register(self, strategy: BaseStrategy) -> None:
        """Register a strategy instance."""
        sid = strategy.strategy_id
        if sid in self._strategies:
            logger.warning("strategy_already_registered", strategy_id=sid)
        self._strategies[sid] = strategy
        logger.info("strategy_registered", strategy_id=sid)

    def get(self, strategy_id: str | StrategyId) -> BaseStrategy:
        """Get a strategy by ID. Raises KeyError if not found."""
        key = strategy_id.value if isinstance(strategy_id, StrategyId) else strategy_id
        if key not in self._strategies:
            raise KeyError(f"Strategy '{key}' not registered. Available: {self.list_ids()}")
        return self._strategies[key]

    def list_ids(self) -> list[str]:
        """Return all registered strategy IDs."""
        return list(self._strategies.keys())

    def list_configs(self) -> list[StrategyConfig]:
        """Return configs for all registered strategies."""
        return [s.config for s in self._strategies.values()]

    def run_one(
        self,
        strategy_id: str | StrategyId,
        candles: pd.DataFrame,
        features: pd.DataFrame | None = None,
        symbol: str = "",
        stock_id: str = "",
    ) -> StrategyResult:
        """Run a single strategy and return its result."""
        strategy = self.get(strategy_id)
        return strategy.run(candles, features, symbol, stock_id)

    def run_all(
        self,
        candles: pd.DataFrame,
        features: pd.DataFrame | None = None,
        symbol: str = "",
        stock_id: str = "",
    ) -> list[StrategyResult]:
        """Run all registered strategies and return results."""
        results: list[StrategyResult] = []
        for sid, strategy in self._strategies.items():
            try:
                result = strategy.run(candles, features, symbol, stock_id)
                results.append(result)
            except Exception:
                logger.exception("strategy_run_failed", strategy_id=sid, symbol=symbol)
        return results

    def __len__(self) -> int:
        return len(self._strategies)

    def __contains__(self, strategy_id: str) -> bool:
        return strategy_id in self._strategies
