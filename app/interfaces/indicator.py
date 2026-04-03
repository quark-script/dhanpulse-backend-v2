"""Indicator protocol — technical indicator computation interface."""

from typing import Protocol

import pandas as pd


class IIndicator(Protocol):
    @property
    def name(self) -> str: ...

    def compute(self, candles: pd.DataFrame) -> pd.Series | pd.DataFrame: ...

    def get_signal(self, candles: pd.DataFrame) -> float:
        """Return signal strength from -1.0 (bearish) to +1.0 (bullish)."""
        ...
