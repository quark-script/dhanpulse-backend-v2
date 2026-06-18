"""CatBoost binary classifier wrapper for signal filtering (issue #28).

Same interface as app.ml.models.lgbm_classifier.SignalClassifier so it
can be driven by the same walk-forward harness via SignalClassifierTrainer's
model_factory. Categorical columns are passed via CatBoost's cat_features
constructor argument instead of LightGBM's pandas "category" dtype
handling; class imbalance uses auto_class_weights="Balanced" instead of
LightGBM's class_weight="balanced".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

if TYPE_CHECKING:
    from pathlib import Path

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]


@dataclass
class CatBoostParams:
    """CatBoost hyperparameters with sensible defaults for small datasets."""

    n_estimators: int = 1500
    learning_rate: float = 0.05
    depth: int = 6
    l2_leaf_reg: float = 3.0
    subsample: float = 0.9
    balance_classes: bool = True
    random_state: int = 42
    thread_count: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "depth": self.depth,
            "l2_leaf_reg": self.l2_leaf_reg,
            "subsample": self.subsample,
            "balance_classes": self.balance_classes,
            "random_state": self.random_state,
            "thread_count": self.thread_count,
        }


@dataclass
class SignalClassifierCatBoost:
    """Binary classifier wrapping CatBoostClassifier.

    Predicts probability that a signal will be profitable after costs.
    """

    params: CatBoostParams = field(default_factory=CatBoostParams)
    feature_names: list[str] = field(default_factory=list)
    _model: CatBoostClassifier | None = None

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series | FloatArray | IntArray,
        eval_set: tuple[pd.DataFrame, pd.Series | FloatArray | IntArray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> SignalClassifierCatBoost:
        """Train on feature matrix x and binary labels y."""
        self.feature_names = list(x.columns)
        cat_features = [c for c in x.columns if str(x[c].dtype) == "category"]

        params = self.params.to_dict()
        balance_classes = params.pop("balance_classes")
        if balance_classes:
            params["auto_class_weights"] = "Balanced"
        if eval_set is not None and early_stopping_rounds is not None:
            params["early_stopping_rounds"] = early_stopping_rounds

        self._model = CatBoostClassifier(
            cat_features=cat_features, verbose=False, **params
        )
        fit_kwargs: dict[str, Any] = {}
        if eval_set is not None and early_stopping_rounds is not None:
            fit_kwargs["eval_set"] = [eval_set]
        self._model.fit(x, y, **fit_kwargs)
        return self

    def predict_proba(self, x: pd.DataFrame) -> FloatArray:
        """Return P(label=1) for each row."""
        if self._model is None:
            raise RuntimeError("Model is not fitted; call fit() first")
        missing = [c for c in self.feature_names if c not in x.columns]
        if missing:
            raise ValueError(f"Missing feature columns at predict time: {missing}")
        proba = self._model.predict_proba(x[self.feature_names])
        return np.asarray(proba, dtype=np.float64)[:, 1]

    def predict(self, x: pd.DataFrame, threshold: float = 0.5) -> IntArray:
        """Binary predictions at the given probability threshold."""
        return (self.predict_proba(x) >= threshold).astype(np.int64)

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """Return tree-based feature importance as a sorted Series.

        importance_type is accepted for interface parity with the other
        wrappers but ignored — CatBoost's default PredictionValuesChange
        importance is always used.
        """
        if self._model is None:
            raise RuntimeError("Model is not fitted; call fit() first")
        values = self._model.get_feature_importance()
        return pd.Series(values, index=self.feature_names).sort_values(ascending=False)

    def save(self, path: str | Path) -> None:
        """Persist the fitted model to disk."""
        if self._model is None:
            raise RuntimeError("Cannot save an unfitted model")
        import joblib

        joblib.dump(
            {
                "model": self._model,
                "feature_names": self.feature_names,
                "params": self.params.to_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> SignalClassifierCatBoost:
        """Load a previously saved model."""
        import joblib

        blob = joblib.load(path)
        inst = cls(
            params=CatBoostParams(**blob["params"]),
            feature_names=blob["feature_names"],
        )
        inst._model = blob["model"]
        return inst
