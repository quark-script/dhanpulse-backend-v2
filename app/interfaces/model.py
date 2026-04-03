"""ML model protocol — train/predict interface."""

from typing import Any, Protocol

import pandas as pd


class IModel(Protocol):
    @property
    def model_id(self) -> str: ...

    def train(self, features: pd.DataFrame, target: pd.Series) -> dict[str, Any]:
        """Train the model. Returns training metrics."""
        ...

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Return predictions (probabilities or values)."""
        ...

    def save(self, path: str) -> None: ...

    def load(self, path: str) -> None: ...
