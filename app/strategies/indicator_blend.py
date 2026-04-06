"""Indicator blend baseline strategy.

Port of the original TypeScript prediction service. Uses weighted voting
from 5 indicators (VWAP, RSI, EMA crossover, volume spike, supertrend)
with a confirmation multiplier when enough indicators agree.

This strategy exists as a baseline to compare against the new strategies
(ORB, trend following, mean reversion). It replicates the exact logic
from the old codebase.

Original weights (from config.ts):
  VWAP: 1.5, RSI: 1.0, EMA_CROSSOVER: 1.0, VOLUME_SPIKE: 1.5, SUPERTREND: 1.2
Original thresholds:
  MIN_CONFIRMATIONS: 3, CONFIRMATION_MULTIPLIER: 1.2
"""

from datetime import time

import pandas as pd
import structlog

from app.domain.enums import DirectionType, Interval, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig
from app.indicators.registry import IndicatorRegistry
from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)

# Original TypeScript weights (all 5 indicators)
DEFAULT_WEIGHTS: dict[str, float] = {
    "vwap": 1.5,
    "rsi_14": 1.0,
    "ema_9_21": 1.0,
    "volume_spike": 1.5,
    "supertrend": 1.2,
}
DEFAULT_MIN_CONFIRMATIONS = 3
DEFAULT_CONFIRMATION_MULTIPLIER = 1.2


class IndicatorBlendStrategy(BaseStrategy):
    """Weighted indicator voting strategy (baseline).

    Replicates the original TypeScript prediction logic:
    1. Each indicator produces a signal in [-1, +1]
    2. Multiply each signal by its weight
    3. Sum weighted signals to get total score
    4. If >= min_confirmations agree, apply confirmation multiplier
    5. Direction = majority vote (bullish vs bearish count)

    Parameters:
        weights: Dict mapping indicator name to weight
        min_confirmations: Minimum agreeing indicators to boost score
        confirmation_multiplier: Score multiplier when confirmations met
    """

    def __init__(
        self,
        indicator_registry: IndicatorRegistry | None = None,
        weights: dict[str, float] | None = None,
        min_confirmations: int = DEFAULT_MIN_CONFIRMATIONS,
        confirmation_multiplier: float = DEFAULT_CONFIRMATION_MULTIPLIER,
    ) -> None:
        self._weights = weights or DEFAULT_WEIGHTS.copy()
        self._min_confirmations = min_confirmations
        self._confirmation_multiplier = confirmation_multiplier
        super().__init__(indicator_registry=indicator_registry)

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.INDICATOR_BLEND,
            display_name="Indicator Blend (Baseline)",
            description="Weighted 5-indicator voting — port of original TypeScript logic",
            version="1.0.0",
            interval=Interval.MIN_5,
            warmup_candles=30,
            earliest_entry=time(9, 30),
            latest_entry=time(15, 0),
            force_exit_time=time(15, 15),
            default_stop_pct=0.5,
            default_target_pct=1.0,
            parameters={
                "min_confirmations": self._min_confirmations,
                "confirmation_multiplier": self._confirmation_multiplier,
                **{f"weight_{k}": v for k, v in self._weights.items()},
            },
        )

    @property
    def required_indicators(self) -> list[str]:
        return list(self._weights.keys())

    # ── Core logic ───────────────────────────────────────────────────

    def _generate(
        self,
        candles: pd.DataFrame,
        indicators: pd.DataFrame,
        features: pd.DataFrame | None,
    ) -> list[Signal]:
        close = candles["close"].iloc[-1]

        # Collect signals from each indicator using get_signal()
        signals_map = self._get_indicator_signals(candles)
        if not signals_map:
            return []

        # Weighted scoring (exact port of TS logic)
        total_score = 0.0
        bullish_count = 0
        bearish_count = 0

        for name, signal_value in signals_map.items():
            weight = self._weights.get(name, 1.0)
            total_score += signal_value * weight

            if signal_value > 0:
                bullish_count += 1
            elif signal_value < 0:
                bearish_count += 1

        max_confirmations = max(bullish_count, bearish_count)

        # Apply confirmation multiplier
        if max_confirmations >= self._min_confirmations:
            total_score *= self._confirmation_multiplier

        # Determine direction (matches TS logic exactly)
        direction = DirectionType.NO_SIGNAL
        if max_confirmations >= self._min_confirmations:
            if bullish_count > bearish_count and total_score > 0:
                direction = DirectionType.LONG
            elif bearish_count > bullish_count and total_score < 0:
                direction = DirectionType.SHORT

        if direction == DirectionType.NO_SIGNAL:
            return []

        # Conviction = rounded total score (matches TS: conviction_score)
        conviction = round(total_score, 2)
        conviction = max(-10.0, min(10.0, conviction))

        signal = Signal(
            stock_id="",
            symbol="",
            direction=direction,
            strategy_id=StrategyId.INDICATOR_BLEND,
            entry_price=close,
            conviction=conviction,
        )
        # Apply default stops from base class
        signal = self._apply_default_stops(signal, close)

        return [signal]

    def _get_indicator_signals(self, candles: pd.DataFrame) -> dict[str, float]:
        """Get signal strength [-1, +1] from each indicator via registry."""
        if self._indicator_registry is None:
            return {}

        signals: dict[str, float] = {}
        for name in self._weights:
            try:
                indicator = self._indicator_registry.get(name)
                signals[name] = indicator.get_signal(candles)
            except KeyError:
                self._log.warning("indicator_not_found", indicator=name)

        return signals
