"""Ensemble of binary signal classifiers (issue #28).

Combines any models that share the SignalClassifier interface
(fit/predict_proba/feature_importance/feature_names — see
app.ml.training.signal_classifier_trainer.BinaryScorer) via probability
averaging or majority voting. Lets the same walk-forward harness compare
LightGBM, XGBoost, and CatBoost individually against an ensemble of all
three.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]

EnsembleMode = Literal["average", "vote"]


@dataclass
class EnsembleClassifier:
    """Averages or majority-votes predict_proba across multiple base models.

    Each base model is fit independently with its own fit() call (model
    types differ enough — categorical handling, class-imbalance params —
    that a shared training loop per base model isn't worthwhile here).
    """

    models: list[Any] = field(default_factory=list)
    mode: EnsembleMode = "average"
    feature_names: list[str] = field(default_factory=list)

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series | FloatArray | IntArray,
        eval_set: tuple[pd.DataFrame, pd.Series | FloatArray | IntArray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> EnsembleClassifier:
        """Fit every base model on the same data."""
        if not self.models:
            raise ValueError("EnsembleClassifier needs at least one base model")
        self.feature_names = list(x.columns)
        for model in self.models:
            model.fit(x, y, eval_set=eval_set, early_stopping_rounds=early_stopping_rounds)
        return self

    def predict_proba(self, x: pd.DataFrame) -> FloatArray:
        """Average (or vote-derived) P(label=1) across base models."""
        if not self.models:
            raise RuntimeError("Model is not fitted; call fit() first")
        probas = np.stack([model.predict_proba(x) for model in self.models], axis=0)
        if self.mode == "average":
            return np.asarray(probas.mean(axis=0), dtype=np.float64)
        votes = (probas >= 0.5).astype(np.float64)
        return np.asarray(votes.mean(axis=0), dtype=np.float64)

    def predict(self, x: pd.DataFrame, threshold: float = 0.5) -> IntArray:
        """Binary predictions at the given probability/vote-share threshold."""
        return (self.predict_proba(x) >= threshold).astype(np.int64)

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """Average each base model's feature importance, reindexed to a common axis."""
        if not self.models:
            raise RuntimeError("Model is not fitted; call fit() first")
        per_model = [
            model.feature_importance(importance_type).reindex(self.feature_names).fillna(0.0)
            for model in self.models
        ]
        stacked = pd.concat(per_model, axis=1)
        return stacked.mean(axis=1).sort_values(ascending=False)

    def save(self, path: str | Path) -> None:
        """Persist all base models and ensemble config to disk."""
        if not self.models:
            raise RuntimeError("Cannot save an unfitted model")
        import joblib

        joblib.dump(
            {
                "models": self.models,
                "mode": self.mode,
                "feature_names": self.feature_names,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> EnsembleClassifier:
        """Load a previously saved ensemble."""
        import joblib

        blob = joblib.load(path)
        return cls(
            models=blob["models"],
            mode=blob["mode"],
            feature_names=blob["feature_names"],
        )
