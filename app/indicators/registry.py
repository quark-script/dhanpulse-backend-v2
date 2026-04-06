"""Indicator registry — discover and compute all indicators."""

from typing import Any

import pandas as pd

from app.indicators.adx import ADXIndicator
from app.indicators.atr import ATRIndicator
from app.indicators.bollinger import BollingerBands
from app.indicators.ema import EMACrossover
from app.indicators.macd import MACDIndicator
from app.indicators.rsi import RSIIndicator
from app.indicators.stochastic import StochasticIndicator
from app.indicators.supertrend import SupertrendIndicator
from app.indicators.volume_spike import VolumeSpikeIndicator
from app.indicators.vwap import VWAPIndicator

# Type alias for any indicator that matches IIndicator protocol
Indicator = Any


class IndicatorRegistry:
    """Registry for technical indicators."""

    def __init__(self) -> None:
        self._indicators: dict[str, Indicator] = {}

    def register(self, indicator: Indicator) -> None:
        self._indicators[indicator.name] = indicator

    def get(self, name: str) -> Indicator:
        if name not in self._indicators:
            raise KeyError(f"Indicator '{name}' not registered")
        return self._indicators[name]

    def names(self) -> list[str]:
        return list(self._indicators.keys())

    def compute_all(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Run all registered indicators and return combined DataFrame."""
        results: list[pd.Series | pd.DataFrame] = []
        for indicator in self._indicators.values():
            result = indicator.compute(candles)
            results.append(result)
        if not results:
            return pd.DataFrame(index=candles.index)
        return pd.concat(results, axis=1)

    def get_all_signals(self, candles: pd.DataFrame) -> dict[str, float]:
        """Get signal strength from all indicators."""
        return {
            name: ind.get_signal(candles)
            for name, ind in self._indicators.items()
        }


def get_default_registry() -> IndicatorRegistry:
    """Factory that returns registry with all standard indicators."""
    registry = IndicatorRegistry()
    registry.register(RSIIndicator())
    registry.register(EMACrossover())
    registry.register(VWAPIndicator())
    registry.register(MACDIndicator())
    registry.register(BollingerBands())
    registry.register(ADXIndicator())
    registry.register(SupertrendIndicator())
    registry.register(ATRIndicator())
    registry.register(StochasticIndicator())
    registry.register(VolumeSpikeIndicator())
    return registry
