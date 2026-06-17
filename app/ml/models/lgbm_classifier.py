"""LightGBM binary classifier wrapper for signal filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

if TYPE_CHECKING:
    from pathlib import Path

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]


@dataclass
class LGBMParams:
    """LightGBM hyperparameters with sensible defaults for small datasets."""

    n_estimators: int = 1500
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 20
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_alpha: float = 0.0
    reg_lambda: float = 0.0
    class_weight: str | None = "balanced"
    random_state: int = 42
    n_jobs: int = -1
    verbose: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
        }


@dataclass
class SignalClassifier:
    """Binary classifier wrapping LGBMClassifier.

    Predicts probability that a signal will be profitable after costs.
    """

    params: LGBMParams = field(default_factory=LGBMParams)
    feature_names: list[str] = field(default_factory=list)
    _model: LGBMClassifier | None = None

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series | FloatArray | IntArray,
        eval_set: tuple[pd.DataFrame, pd.Series | FloatArray | IntArray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> SignalClassifier:
        """Train on feature matrix x and binary labels y.

        If eval_set is given, stops adding trees once validation loss
        stops improving for early_stopping_rounds — caps overfitting from
        a fixed large n_estimators.
        """
        import lightgbm as lgb

        self.feature_names = list(x.columns)
        self._model = LGBMClassifier(**self.params.to_dict())
        callbacks = None
        fit_kwargs: dict[str, Any] = {}
        if eval_set is not None and early_stopping_rounds is not None:
            fit_kwargs["eval_set"] = [eval_set]
            callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        self._model.fit(x, y, callbacks=callbacks, **fit_kwargs)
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
        booster = self._model.booster_
        values = booster.feature_importance(importance_type=importance_type)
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
    def load(cls, path: str | Path) -> SignalClassifier:
        """Load a previously saved model."""
        import joblib

        blob = joblib.load(path)
        inst = cls(
            params=LGBMParams(**blob["params"]),
            feature_names=blob["feature_names"],
        )
        inst._model = blob["model"]
        return inst
