"""Strategy protocol — signal generation interface."""

from typing import Protocol

import pandas as pd

from app.domain.prediction import Signal


class IStrategy(Protocol):
    @property
    def strategy_id(self) -> str: ...

    def generate_signals(
        self, candles: pd.DataFrame, features: pd.DataFrame
    ) -> list[Signal]: ...

    @property
    def required_features(self) -> list[str]: ...
