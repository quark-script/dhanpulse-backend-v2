"""Walk-forward training for the signal return regressor.

Mirrors signal_classifier_trainer.py's structure but predicts the
continuous net_return_pct outcome of a signal instead of a binary
profitable/not-profitable label. No probability calibration step is
needed since the target is already a real-valued return.

Designed as the Phase 5 reference pipeline for issue #27:
    - Dataset: app.ml.dataset.signal_dataset.SignalDatasetBuilder
    - Splitter: app.ml.dataset.splitter.WalkForwardSplitter
    - Model:    app.ml.models.lgbm_regressor.SignalRegressor

Spec deviation: issue #27 asks to train on a "net_return_15m" target.
No such column exists in the dataset schema — the closest available
continuous outcome is net_return_pct, the realized return after the
backtest engine's own exit logic (stop-loss/target/forced exit at
15:15), not a fixed 15-minute horizon. This trainer targets
net_return_pct and that substitution should be called out wherever
results from this trainer are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np
import pandas as pd
import structlog
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.dataset.signal_dataset import META_COLUMNS
from app.ml.dataset.splitter import WalkForwardSplitter
from app.ml.models.lgbm_regressor import LGBMRegressorParams, SignalRegressor
from app.ml.training.feature_columns import CATEGORICAL_COLUMNS, select_feature_columns

logger = structlog.get_logger(__name__)

TARGET_COLUMN = "net_return_pct"
TIMESTAMP_COLUMN = "timestamp"


@dataclass
class RegressorFoldResult:
    """Metrics and artifacts from a single walk-forward fold."""

    fold: int
    train_size: int
    val_size: int
    mae: float
    rmse: float
    r2: float | None
    spearman: float | None
    directional_accuracy: float
    val_indices: list[int] = field(default_factory=list)
    val_predictions: list[float] = field(default_factory=list)
    feature_importance: dict[str, float] = field(default_factory=dict)

    def to_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "train_size": float(self.train_size),
            "val_size": float(self.val_size),
            "mae": self.mae,
            "rmse": self.rmse,
            "directional_accuracy": self.directional_accuracy,
        }
        if self.r2 is not None:
            out["r2"] = self.r2
        if self.spearman is not None:
            out["spearman"] = self.spearman
        return out


@dataclass
class RegressorTrainingResult:
    """Aggregated output from walk-forward regressor training."""

    folds: list[RegressorFoldResult]
    oof_predictions: pd.DataFrame  # columns: index, timestamp, y_true, y_pred, fold,
    # strategy_id, symbol, direction
    feature_importance_mean: pd.Series
    feature_importance_std: pd.Series
    permutation_importance: pd.Series | None
    final_model: SignalRegressor | None

    def summary(self) -> dict[str, float]:
        if not self.folds:
            return {}
        r2s = [f.r2 for f in self.folds if f.r2 is not None]
        spearmans = [f.spearman for f in self.folds if f.spearman is not None]
        return {
            "num_folds": float(len(self.folds)),
            "mean_mae": float(np.mean([f.mae for f in self.folds])),
            "mean_rmse": float(np.mean([f.rmse for f in self.folds])),
            "mean_r2": float(np.mean(r2s)) if r2s else float("nan"),
            "mean_spearman": float(np.mean(spearmans)) if spearmans else float("nan"),
            "mean_directional_accuracy": float(
                np.mean([f.directional_accuracy for f in self.folds])
            ),
            "total_val_rows": float(sum(f.val_size for f in self.folds)),
        }


class SignalRegressorTrainer:
    """Walk-forward trainer for the signal return regressor."""

    def __init__(
        self,
        splitter: WalkForwardSplitter | None = None,
        params: LGBMRegressorParams | None = None,
        compute_permutation_importance: bool = False,
        permutation_repeats: int = 5,
        random_state: int = 42,
        early_stopping_rounds: int | None = 30,
        early_stop_frac: float = 0.15,
        model_factory: Callable[[], SignalRegressor] | None = None,
    ) -> None:
        self._splitter = splitter or WalkForwardSplitter()
        self._params = params or LGBMRegressorParams()
        self._do_permutation = compute_permutation_importance
        self._perm_repeats = permutation_repeats
        self._random_state = random_state
        self._early_stopping_rounds = early_stopping_rounds
        self._early_stop_frac = early_stop_frac
        self._model_factory = model_factory or (
            lambda: SignalRegressor(params=self._params)
        )

    def feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Feature columns = numeric columns plus categorical signal context."""
        return select_feature_columns(df, META_COLUMNS, TARGET_COLUMN)

    def train(self, df: pd.DataFrame) -> RegressorTrainingResult:
        """Run walk-forward training and return aggregated result."""
        if df.empty:
            raise ValueError("Dataset is empty")
        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"Dataset must contain '{TARGET_COLUMN}' column")
        if TIMESTAMP_COLUMN not in df.columns:
            raise ValueError(f"Dataset must contain '{TIMESTAMP_COLUMN}' column")

        df = df.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
        feature_cols = self.feature_columns(df)
        if not feature_cols:
            raise ValueError("No numeric feature columns found")

        cat_cols = [c for c in CATEGORICAL_COLUMNS if c in feature_cols]
        num_cols = [c for c in feature_cols if c not in cat_cols]

        x_all = df[feature_cols].copy()
        x_all[num_cols] = x_all[num_cols].astype(float).fillna(0.0)
        for c in cat_cols:
            x_all[c] = x_all[c].astype("category")
        y_all = df[TARGET_COLUMN].astype(float)

        splits = self._splitter.split(df, timestamp_col=TIMESTAMP_COLUMN)
        if not splits:
            raise ValueError(
                "Walk-forward splitter produced no folds; "
                "check the date range and splitter settings"
            )

        folds: list[RegressorFoldResult] = []
        importances: list[pd.Series] = []
        oof_records: list[dict[str, Any]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
            x_train, y_train = x_all.iloc[train_idx], y_all.iloc[train_idx]
            x_val, y_val = x_all.iloc[val_idx], y_all.iloc[val_idx]

            model = self._model_factory()
            x_fit, y_fit, eval_set = self._carve_eval_tail(x_train, y_train)
            model.fit(
                x_fit,
                y_fit,
                eval_set=eval_set,
                early_stopping_rounds=self._early_stopping_rounds if eval_set else None,
            )
            y_pred = model.predict(x_val)

            fold = self._evaluate_fold(
                fold_idx=fold_idx,
                y_train=y_train,
                y_val=y_val,
                y_pred=y_pred,
                val_idx=val_idx,
                model=model,
            )
            folds.append(fold)
            importances.append(model.feature_importance("gain"))

            for position, original_idx in enumerate(val_idx):
                row = df.iloc[original_idx]
                oof_records.append(
                    {
                        "index": int(original_idx),
                        TIMESTAMP_COLUMN: row[TIMESTAMP_COLUMN],
                        "y_true": float(y_val.iloc[position]),
                        "y_pred": float(y_pred[position]),
                        "fold": fold_idx,
                        "strategy_id": row["strategy_id"],
                        "symbol": row["symbol"],
                        "direction": row["direction"],
                    }
                )

        if not folds:
            raise RuntimeError("All folds were skipped; cannot produce a model")

        oof_df = pd.DataFrame(oof_records)
        importance_mean, importance_std = self._aggregate_importance(
            importances, feature_cols
        )

        x_fit_final, y_fit_final, eval_set_final = self._carve_eval_tail(x_all, y_all)
        final_model = self._model_factory()
        final_model.fit(
            x_fit_final,
            y_fit_final,
            eval_set=eval_set_final,
            early_stopping_rounds=self._early_stopping_rounds if eval_set_final else None,
        )
        perm_imp = None
        if self._do_permutation:
            perm_imp = self._permutation_importance(final_model, x_all, y_all)

        return RegressorTrainingResult(
            folds=folds,
            oof_predictions=oof_df,
            feature_importance_mean=importance_mean,
            feature_importance_std=importance_std,
            permutation_importance=perm_imp,
            final_model=final_model,
        )

    def _carve_eval_tail(
        self, x_train: pd.DataFrame, y_train: pd.Series
    ) -> tuple[pd.DataFrame, pd.Series, tuple[pd.DataFrame, pd.Series] | None]:
        """Split off a chronological tail of the training window for early stopping."""
        if self._early_stopping_rounds is None:
            return x_train, y_train, None

        n_train = len(x_train)
        cut = int(n_train * (1 - self._early_stop_frac))
        x_fit, y_fit = x_train.iloc[:cut], y_train.iloc[:cut]
        x_eval, y_eval = x_train.iloc[cut:], y_train.iloc[cut:]

        if len(x_eval) == 0:
            return x_train, y_train, None
        return x_fit, y_fit, (x_eval, y_eval)

    def _evaluate_fold(
        self,
        fold_idx: int,
        y_train: pd.Series,
        y_val: pd.Series,
        y_pred: np.ndarray[Any, np.dtype[np.float64]],
        val_idx: list[int],
        model: SignalRegressor,
    ) -> RegressorFoldResult:
        mae = float(mean_absolute_error(y_val, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
        r2 = float(r2_score(y_val, y_pred)) if len(y_val) >= 2 else None

        spearman = None
        if len(y_val) >= 2 and y_val.nunique() > 1:
            corr, _p = spearmanr(y_val, y_pred)
            spearman = float(corr) if not np.isnan(corr) else None

        nonzero = y_val != 0
        directional_accuracy = (
            float(np.mean(np.sign(y_val[nonzero]) == np.sign(y_pred[nonzero.values])))
            if nonzero.any()
            else float("nan")
        )

        return RegressorFoldResult(
            fold=fold_idx,
            train_size=len(y_train),
            val_size=len(y_val),
            mae=mae,
            rmse=rmse,
            r2=r2,
            spearman=spearman,
            directional_accuracy=directional_accuracy,
            val_indices=list(val_idx),
            val_predictions=list(map(float, y_pred)),
            feature_importance=dict(
                zip(
                    model.feature_names,
                    map(
                        float,
                        model.feature_importance("gain")
                        .reindex(model.feature_names)
                        .values,
                    ),
                    strict=True,
                )
            ),
        )

    def _aggregate_importance(
        self, importances: list[pd.Series], feature_cols: list[str]
    ) -> tuple[pd.Series, pd.Series]:
        if not importances:
            zero = pd.Series(0.0, index=feature_cols)
            return zero, zero
        aligned = [imp.reindex(feature_cols).fillna(0.0) for imp in importances]
        stacked = pd.concat(aligned, axis=1)
        mean = stacked.mean(axis=1).sort_values(ascending=False)
        std = stacked.std(axis=1).reindex(mean.index)
        return mean, std

    def _permutation_importance(
        self,
        model: SignalRegressor,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> pd.Series:
        class _Estimator:
            def __init__(self, inner: SignalRegressor) -> None:
                self._inner = inner

            def fit(self, *_: Any, **__: Any) -> _Estimator:
                return self

            def predict(
                self, x: pd.DataFrame
            ) -> np.ndarray[Any, np.dtype[np.float64]]:
                return self._inner.predict(x)

            def score(self, x: pd.DataFrame, y: pd.Series) -> float:
                return float(r2_score(y, self._inner.predict(x)))

        result = permutation_importance(
            _Estimator(model),
            x,
            y,
            n_repeats=self._perm_repeats,
            random_state=self._random_state,
            scoring=None,
        )
        return pd.Series(
            result.importances_mean, index=model.feature_names
        ).sort_values(ascending=False)
