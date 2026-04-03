"""Feature protocol — ML feature computation interface."""

from typing import Protocol

import pandas as pd


class IFeature(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def columns(self) -> list[str]: ...

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame: ...
