"""XGBoost binary classifier wrapper for signal filtering (issue #28).

Same interface as app.ml.models.lgbm_classifier.SignalClassifier so it
can be driven by the same walk-forward harness via SignalClassifierTrainer's
model_factory. Categorical columns use XGBoost's native categorical
support (enable_categorical + tree_method="hist") instead of LightGBM's
pandas "category" dtype handling; class imbalance uses scale_pos_weight
(computed from the training labels) instead of LightGBM's class_weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

if TYPE_CHECKING:
    from pathlib import Path

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]


@dataclass
class XGBParams:
    """XGBoost hyperparameters with sensible defaults for small datasets."""

    n_estimators: int = 1500
    learning_rate: float = 0.05
    max_depth: int = 6
    min_child_weight: float = 1.0
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    balance_classes: bool = True
    random_state: int = 42
    n_jobs: int = -1
    tree_method: str = "hist"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "balance_classes": self.balance_classes,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "tree_method": self.tree_method,
        }


@dataclass
class SignalClassifierXGB:
    """Binary classifier wrapping XGBClassifier.

    Predicts probability that a signal will be profitable after costs.
    """

    params: XGBParams = field(default_factory=XGBParams)
    feature_names: list[str] = field(default_factory=list)
    _model: XGBClassifier | None = None

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series | FloatArray | IntArray,
        eval_set: tuple[pd.DataFrame, pd.Series | FloatArray | IntArray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> SignalClassifierXGB:
        """Train on feature matrix x and binary labels y."""
        self.feature_names = list(x.columns)
        params = self.params.to_dict()
        balance_classes = params.pop("balance_classes")
        if balance_classes:
            y_arr = np.asarray(y)
            n_pos = max(1, int((y_arr == 1).sum()))
            n_neg = max(1, int((y_arr == 0).sum()))
            params["scale_pos_weight"] = n_neg / n_pos
        if eval_set is not None and early_stopping_rounds is not None:
            params["early_stopping_rounds"] = early_stopping_rounds

        self._model = XGBClassifier(enable_categorical=True, **params)
        fit_kwargs: dict[str, Any] = {}
        if eval_set is not None and early_stopping_rounds is not None:
            fit_kwargs["eval_set"] = [eval_set]
            fit_kwargs["verbose"] = False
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
        """Return tree-based feature importance as a sorted Series."""
        if self._model is None:
            raise RuntimeError("Model is not fitted; call fit() first")
        booster = self._model.get_booster()
        scores = booster.get_score(importance_type=importance_type)
        values = [scores.get(name, 0.0) for name in self.feature_names]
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
    def load(cls, path: str | Path) -> SignalClassifierXGB:
        """Load a previously saved model."""
        import joblib

        blob = joblib.load(path)
        inst = cls(
            params=XGBParams(**blob["params"]),
            feature_names=blob["feature_names"],
        )
        inst._model = blob["model"]
        return inst
