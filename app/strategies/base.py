"""Base strategy — shared logic for all concrete strategies."""

from abc import abstractmethod
from datetime import time

import pandas as pd
import structlog

from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig, StrategyResult
from app.indicators.registry import IndicatorRegistry

logger = structlog.get_logger(__name__)


class BaseStrategy:
    """Shared infrastructure for trading strategies.

    Subclasses MUST implement:
        - `_build_config() -> StrategyConfig`
        - `_generate(candles, indicators, features) -> list[Signal]`

    BaseStrategy provides:
        - Candle validation (warmup, required columns)
        - Market hours filtering
        - Indicator computation via IndicatorRegistry
        - Signal direction filtering
        - Signal capping (max_signals_per_run)
        - Structured logging
    """

    REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}

    def __init__(self, indicator_registry: IndicatorRegistry | None = None) -> None:
        self._config = self._build_config()
        self._indicator_registry = indicator_registry
        self._log = logger.bind(strategy_id=self._config.strategy_id)

    # ── Protocol properties ─────────────────────────────────────────

    @property
    def config(self) -> StrategyConfig:
        return self._config

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id.value

    @property
    def required_indicators(self) -> list[str]:
        """Override in subclass to declare indicator dependencies."""
        return []

    @property
    def required_features(self) -> list[str]:
        """Override in subclass if ML features are needed."""
        return []

    # ── Abstract methods for subclasses ─────────────────────────────

    @abstractmethod
    def _build_config(self) -> StrategyConfig:
        """Return the strategy's configuration."""
        ...

    @abstractmethod
    def _generate(
        self,
        candles: pd.DataFrame,
        indicators: pd.DataFrame,
        features: pd.DataFrame | None,
    ) -> list[Signal]:
        """Core signal generation logic. Implemented by each strategy."""
        ...

    # ── Public API ──────────────────────────────────────────────────

    def validate_candles(self, candles: pd.DataFrame) -> bool:
        """Check minimum data requirements."""
        if candles.empty:
            return False
        missing = self.REQUIRED_COLUMNS - set(candles.columns)
        if missing:
            self._log.warning("missing_columns", missing=missing)
            return False
        if len(candles) < self._config.warmup_candles:
            self._log.debug(
                "insufficient_warmup",
                rows=len(candles),
                required=self._config.warmup_candles,
            )
            return False
        return True

    def generate_signals(
        self,
        candles: pd.DataFrame,
        features: pd.DataFrame | None = None,
        precomputed_indicators: pd.DataFrame | None = None,
    ) -> list[Signal]:
        """Generate signals with validation, indicator computation, and filtering."""
        if not self.validate_candles(candles):
            return []

        indicators = precomputed_indicators if precomputed_indicators is not None else self._compute_indicators(candles)
        raw_signals = self._generate(candles, indicators, features)

        # Filter by allowed directions
        filtered = [
            s for s in raw_signals
            if s.direction in self._config.allowed_directions
        ]

        # Cap signal count
        return filtered[: self._config.max_signals_per_run]

    def run(
        self,
        candles: pd.DataFrame,
        features: pd.DataFrame | None = None,
        symbol: str = "",
        stock_id: str = "",
    ) -> StrategyResult:
        """Full execution: validate → generate → wrap result."""
        signals = self.generate_signals(candles, features)

        # Stamp symbol/stock_id on signals that don't have them
        stamped: list[Signal] = []
        for sig in signals:
            updates: dict[str, str] = {}
            if not sig.symbol and symbol:
                updates["symbol"] = symbol
            if not sig.stock_id and stock_id:
                updates["stock_id"] = stock_id
            stamped.append(sig.model_copy(update=updates) if updates else sig)

        result = StrategyResult(
            strategy_id=StrategyId(self.strategy_id),
            signals=stamped,
            stocks_analyzed=1,
            signals_generated=len(signals),
        )
        self._log.info(
            "strategy_run_complete",
            symbol=symbol,
            signals=len(signals),
        )
        return result

    # ── Helpers ──────────────────────────────────────────────────────

    def _compute_indicators(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Compute required indicators via the registry."""
        if self._indicator_registry is None or not self.required_indicators:
            return pd.DataFrame(index=candles.index)

        results: list[pd.Series | pd.DataFrame] = []
        for name in self.required_indicators:
            try:
                indicator = self._indicator_registry.get(name)
                results.append(indicator.compute(candles))
            except KeyError:
                self._log.warning("indicator_not_found", indicator=name)

        if not results:
            return pd.DataFrame(index=candles.index)
        return pd.concat(results, axis=1)

    def is_within_trading_hours(
        self,
        current_time: time,
        earliest: time | None = None,
        latest: time | None = None,
    ) -> bool:
        """Check if current time is within allowed entry window."""
        start = earliest or self._config.earliest_entry
        end = latest or self._config.latest_entry
        return start <= current_time <= end

    def _apply_default_stops(
        self,
        signal: Signal,
        entry_price: float,
    ) -> Signal:
        """Fill in stop_loss and target_price if not set by the strategy."""
        if signal.stop_loss is None and self._config.default_stop_pct > 0:
            if signal.direction == DirectionType.LONG:
                signal.stop_loss = entry_price * (1 - self._config.default_stop_pct / 100)
            else:
                signal.stop_loss = entry_price * (1 + self._config.default_stop_pct / 100)

        if signal.target_price is None and self._config.default_target_pct > 0:
            if signal.direction == DirectionType.LONG:
                signal.target_price = entry_price * (1 + self._config.default_target_pct / 100)
            else:
                signal.target_price = entry_price * (1 - self._config.default_target_pct / 100)

        return signal
