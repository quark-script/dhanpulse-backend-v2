"""Walk-forward training + calibration for the signal classifier.

Given a signal-level dataset, trains LightGBM binary classifiers across
time-based folds, collects out-of-fold predictions, calibrates them with
isotonic regression, and reports per-fold and aggregate metrics.

Designed to be the Phase 5 reference pipeline for issue #26:
    - Dataset: app.ml.dataset.signal_dataset.SignalDatasetBuilder
    - Splitter: app.ml.dataset.splitter.WalkForwardSplitter
    - Model:    app.ml.models.lgbm_classifier.SignalClassifier
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np
import pandas as pd
import structlog
from sklearn.calibration import IsotonicRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    precision_score,
    roc_auc_score,
)

from app.ml.dataset.signal_dataset import META_COLUMNS
from app.ml.dataset.splitter import WalkForwardSplitter
from app.ml.models.lgbm_classifier import LGBMParams, SignalClassifier
from app.ml.training.feature_columns import CATEGORICAL_COLUMNS, select_feature_columns

logger = structlog.get_logger(__name__)

LABEL_COLUMN = "label"
TIMESTAMP_COLUMN = "timestamp"


class BinaryScorer(Protocol):
    """Common shape implemented by SignalClassifier and the XGBoost/CatBoost/
    ensemble wrappers (#28) — lets SignalClassifierTrainer's walk-forward CV
    harness drive any of them interchangeably."""

    feature_names: list[str]

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series,
        eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> BinaryScorer: ...

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray[Any, np.dtype[np.float64]]: ...

    def feature_importance(self, importance_type: str = "gain") -> pd.Series: ...


@dataclass
class FoldResult:
    """Metrics and artifacts from a single walk-forward fold."""

    fold: int
    train_size: int
    val_size: int
    train_pos_rate: float
    val_pos_rate: float
    auc: float | None
    log_loss: float
    brier: float
    precision_at_top_decile: float | None
    val_indices: list[int] = field(default_factory=list)
    val_predictions: list[float] = field(default_factory=list)
    feature_importance: dict[str, float] = field(default_factory=dict)

    def to_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "train_size": float(self.train_size),
            "val_size": float(self.val_size),
            "train_pos_rate": self.train_pos_rate,
            "val_pos_rate": self.val_pos_rate,
            "log_loss": self.log_loss,
            "brier": self.brier,
        }
        if self.auc is not None:
            out["auc"] = self.auc
        if self.precision_at_top_decile is not None:
            out["precision_at_top_decile"] = self.precision_at_top_decile
        return out


@dataclass
class TrainingResult:
    """Aggregated output from walk-forward training."""

    folds: list[FoldResult]
    oof_predictions: pd.DataFrame  # columns: index, timestamp, y_true, y_pred, y_cal,
    # net_return_pct, strategy_id, symbol, direction
    calibrator: IsotonicRegression | None
    feature_importance_mean: pd.Series
    feature_importance_std: pd.Series
    permutation_importance: pd.Series | None
    final_model: BinaryScorer | None

    def summary(self) -> dict[str, float]:
        if not self.folds:
            return {}
        aucs = [f.auc for f in self.folds if f.auc is not None]
        return {
            "num_folds": float(len(self.folds)),
            "mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
            "mean_log_loss": float(np.mean([f.log_loss for f in self.folds])),
            "mean_brier": float(np.mean([f.brier for f in self.folds])),
            "total_val_rows": float(sum(f.val_size for f in self.folds)),
        }


class SignalClassifierTrainer:
    """Walk-forward trainer for the signal filter classifier."""

    def __init__(
        self,
        splitter: WalkForwardSplitter | None = None,
        params: LGBMParams | None = None,
        top_decile_k: float = 0.1,
        compute_permutation_importance: bool = False,
        permutation_repeats: int = 5,
        random_state: int = 42,
        early_stopping_rounds: int | None = 30,
        early_stop_frac: float = 0.15,
        model_factory: Callable[[], BinaryScorer] | None = None,
    ) -> None:
        self._splitter = splitter or WalkForwardSplitter()
        self._params = params or LGBMParams()
        self._top_k_frac = top_decile_k
        self._do_permutation = compute_permutation_importance
        self._perm_repeats = permutation_repeats
        self._random_state = random_state
        self._early_stopping_rounds = early_stopping_rounds
        self._early_stop_frac = early_stop_frac
        self._model_factory = model_factory or (lambda: SignalClassifier(params=self._params))

    def feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Feature columns = numeric columns plus categorical signal context."""
        return select_feature_columns(df, META_COLUMNS, LABEL_COLUMN)

    def train(self, df: pd.DataFrame) -> TrainingResult:
        """Run walk-forward training and return aggregated result."""
        if df.empty:
            raise ValueError("Dataset is empty")
        if LABEL_COLUMN not in df.columns:
            raise ValueError(f"Dataset must contain '{LABEL_COLUMN}' column")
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
        y_all = df[LABEL_COLUMN].astype(int)

        splits = self._splitter.split(df, timestamp_col=TIMESTAMP_COLUMN)
        if not splits:
            raise ValueError(
                "Walk-forward splitter produced no folds; "
                "check the date range and splitter settings"
            )

        folds: list[FoldResult] = []
        importances: list[pd.Series] = []
        oof_records: list[dict[str, Any]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
            x_train, y_train = x_all.iloc[train_idx], y_all.iloc[train_idx]
            x_val, y_val = x_all.iloc[val_idx], y_all.iloc[val_idx]

            if y_train.nunique() < 2:
                logger.warning(
                    "fold_skipped_single_class",
                    fold=fold_idx,
                    train_size=len(train_idx),
                )
                continue

            model = self._model_factory()
            x_fit, y_fit, eval_set = self._carve_eval_tail(x_train, y_train)
            model.fit(
                x_fit,
                y_fit,
                eval_set=eval_set,
                early_stopping_rounds=self._early_stopping_rounds if eval_set else None,
            )
            y_pred = model.predict_proba(x_val)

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
                        "y_true": int(y_val.iloc[position]),
                        "y_pred": float(y_pred[position]),
                        "fold": fold_idx,
                        "net_return_pct": float(row["net_return_pct"]),
                        "strategy_id": row["strategy_id"],
                        "symbol": row["symbol"],
                        "direction": row["direction"],
                    }
                )

        if not folds:
            raise RuntimeError("All folds were skipped; cannot produce a model")

        oof_df = pd.DataFrame(oof_records)
        calibrator = self._fit_calibrator(oof_df)
        if calibrator is not None:
            oof_df["y_cal"] = calibrator.predict(oof_df["y_pred"].values)
        else:
            oof_df["y_cal"] = oof_df["y_pred"]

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

        return TrainingResult(
            folds=folds,
            oof_predictions=oof_df,
            calibrator=calibrator,
            feature_importance_mean=importance_mean,
            feature_importance_std=importance_std,
            permutation_importance=perm_imp,
            final_model=final_model,
        )

    def _carve_eval_tail(
        self, x_train: pd.DataFrame, y_train: pd.Series
    ) -> tuple[pd.DataFrame, pd.Series, tuple[pd.DataFrame, pd.Series] | None]:
        """Split off a chronological tail of the training window for early stopping.

        Keeps the eval signal in-time (no shuffling) and never touches the
        fold's actual validation set, so early stopping can't leak into the
        reported walk-forward metrics.
        """
        if self._early_stopping_rounds is None:
            return x_train, y_train, None

        n_train = len(x_train)
        cut = int(n_train * (1 - self._early_stop_frac))
        x_fit, y_fit = x_train.iloc[:cut], y_train.iloc[:cut]
        x_eval, y_eval = x_train.iloc[cut:], y_train.iloc[cut:]

        if len(x_eval) == 0 or y_fit.nunique() < 2 or y_eval.nunique() < 2:
            return x_train, y_train, None
        return x_fit, y_fit, (x_eval, y_eval)

    def _evaluate_fold(
        self,
        fold_idx: int,
        y_train: pd.Series,
        y_val: pd.Series,
        y_pred: np.ndarray[Any, np.dtype[np.float64]],
        val_idx: list[int],
        model: BinaryScorer,
    ) -> FoldResult:
        auc = None
        if y_val.nunique() >= 2:
            auc = float(roc_auc_score(y_val, y_pred))
        ll = float(log_loss(y_val, y_pred, labels=[0, 1]))
        brier = float(brier_score_loss(y_val, y_pred))

        precision_top = None
        k = max(1, int(len(y_val) * self._top_k_frac))
        if k < len(y_val) and y_val.sum() > 0:
            order = np.argsort(y_pred)[::-1][:k]
            top_true = y_val.iloc[order]
            top_pred = np.ones(k, dtype=int)
            precision_top = float(
                precision_score(top_true, top_pred, zero_division=0)
            )

        return FoldResult(
            fold=fold_idx,
            train_size=len(y_train),
            val_size=len(y_val),
            train_pos_rate=float(y_train.mean()),
            val_pos_rate=float(y_val.mean()),
            auc=auc,
            log_loss=ll,
            brier=brier,
            precision_at_top_decile=precision_top,
            val_indices=list(val_idx),
            val_predictions=list(map(float, y_pred)),
            feature_importance=dict(
                zip(
                    model.feature_names,
                    map(float, model.feature_importance("gain").reindex(model.feature_names).values),
                    strict=True,
                )
            ),
        )

    def _fit_calibrator(
        self, oof_df: pd.DataFrame
    ) -> IsotonicRegression | None:
        """Fit isotonic regression on out-of-fold predictions."""
        if oof_df.empty or oof_df["y_true"].nunique() < 2:
            return None
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(oof_df["y_pred"].values, oof_df["y_true"].values)
        return calibrator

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
        model: BinaryScorer,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> pd.Series:
        class _Estimator:
            def __init__(self, inner: BinaryScorer) -> None:
                self._inner = inner

            def fit(self, *_: Any, **__: Any) -> _Estimator:
                return self

            def predict(
                self, x: pd.DataFrame
            ) -> np.ndarray[Any, np.dtype[np.float64]]:
                return self._inner.predict_proba(x)

            def score(self, x: pd.DataFrame, y: pd.Series) -> float:
                return float(roc_auc_score(y, self._inner.predict_proba(x)))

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
