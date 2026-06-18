"""LightGBM regressor wrapper — predicts expected net_return_pct for a signal."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

if TYPE_CHECKING:
    from pathlib import Path

FloatArray = np.ndarray[Any, np.dtype[np.float64]]


@dataclass
class LGBMRegressorParams:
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
    objective: str = "regression"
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
            "objective": self.objective,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
        }


@dataclass
class SignalRegressor:
    """Regressor wrapping LGBMRegressor.

    Predicts the expected net_return_pct (after Indian market costs) for
    a signal, instead of a binary profitable/not-profitable label.
    """

    params: LGBMRegressorParams = field(default_factory=LGBMRegressorParams)
    feature_names: list[str] = field(default_factory=list)
    _model: LGBMRegressor | None = None

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series | FloatArray,
        eval_set: tuple[pd.DataFrame, pd.Series | FloatArray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> SignalRegressor:
        """Train on feature matrix x and continuous targets y (net_return_pct)."""
        import lightgbm as lgb

        self.feature_names = list(x.columns)
        self._model = LGBMRegressor(**self.params.to_dict())
        callbacks = None
        fit_kwargs: dict[str, Any] = {}
        if eval_set is not None and early_stopping_rounds is not None:
            fit_kwargs["eval_set"] = [eval_set]
            callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        self._model.fit(x, y, callbacks=callbacks, **fit_kwargs)
        return self

    def predict(self, x: pd.DataFrame) -> FloatArray:
        """Return predicted net_return_pct for each row."""
        if self._model is None:
            raise RuntimeError("Model is not fitted; call fit() first")
        missing = [c for c in self.feature_names if c not in x.columns]
        if missing:
            raise ValueError(f"Missing feature columns at predict time: {missing}")
        pred = self._model.predict(x[self.feature_names])
        return np.asarray(pred, dtype=np.float64)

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
    def load(cls, path: str | Path) -> SignalRegressor:
        """Load a previously saved model."""
        import joblib

        blob = joblib.load(path)
        inst = cls(
            params=LGBMRegressorParams(**blob["params"]),
            feature_names=blob["feature_names"],
        )
        inst._model = blob["model"]
        return inst
