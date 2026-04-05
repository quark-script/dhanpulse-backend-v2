"""Feature registry — discover and compute all ML features."""

from __future__ import annotations

from typing import Any

import pandas as pd

# Type alias for any class matching IFeature protocol
Feature = Any


class FeatureRegistry:
    """Registry for ML feature classes."""

    def __init__(self) -> None:
        self._features: dict[str, Feature] = {}

    def register(self, feature: Feature) -> None:
        self._features[feature.name] = feature

    def get(self, name: str) -> Feature:
        if name not in self._features:
            raise KeyError(f"Feature '{name}' not registered")
        return self._features[name]

    def names(self) -> list[str]:
        return list(self._features.keys())

    @property
    def all_columns(self) -> list[str]:
        cols: list[str] = []
        for feature in self._features.values():
            cols.extend(feature.columns)
        return cols

    def compute_all(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Run all registered features and return combined DataFrame."""
        result = candles.copy()
        for feature in self._features.values():
            computed = feature.compute(candles)
            for col in computed.columns:
                result[col] = computed[col]
        return result


def get_default_registry() -> FeatureRegistry:
    """Factory that returns registry with all standard features registered."""
    from app.features.context import ContextFeatures
    from app.features.cross_sectional import CrossSectionalFeatures
    from app.features.orb import OpeningRangeFeatures
    from app.features.technical import TechnicalFeatures
    from app.features.time_features import TimeFeatures
    from app.features.volatility import VolatilityFeatures
    from app.features.volume import VolumeFeatures
    from app.features.vwap_features import VWAPFeatures

    registry = FeatureRegistry()
    registry.register(TechnicalFeatures())
    registry.register(OpeningRangeFeatures())
    registry.register(VolumeFeatures())
    registry.register(VolatilityFeatures())
    registry.register(VWAPFeatures())
    registry.register(TimeFeatures())
    registry.register(ContextFeatures())
    registry.register(CrossSectionalFeatures())
    return registry
