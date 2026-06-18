"""Tests for walk-forward training of the signal classifier."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.ml.dataset.splitter import WalkForwardSplitter
from app.ml.models.lgbm_classifier import LGBMParams
from app.ml.training.signal_classifier_trainer import (
    SignalClassifierTrainer,
    TrainingResult,
)


def _synthetic_dataset(n_days: int = 90, rows_per_day: int = 8) -> pd.DataFrame:
    """Build a dataset whose label is a noisy function of two features."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    start = datetime(2026, 1, 5)
    for d in range(n_days):
        ts_day = start + timedelta(days=d)
        if ts_day.weekday() >= 5:
            continue
        for r in range(rows_per_day):
            f1 = rng.normal()
            f2 = rng.normal()
            noise_feature = rng.normal()
            score = 1.2 * f1 - 0.6 * f2 + rng.normal(scale=0.3)
            label = int(score > 0)
            net_return = score * 0.1
            rows.append(
                {
                    "timestamp": ts_day + timedelta(minutes=30 * r),
                    "stock_id": "SYN",
                    "symbol": "SYN",
                    "strategy_id": "orb",
                    "direction": "LONG",
                    "entry_price": 100.0,
                    "exit_price": 100.0 + net_return,
                    "exit_reason": "target",
                    "net_return_pct": net_return,
                    "gross_return_pct": net_return + 0.07,
                    "f1": f1,
                    "f2": f2,
                    "noise": noise_feature,
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


class TestSignalClassifierTrainer:
    def test_produces_folds_and_oof(self):
        df = _synthetic_dataset(n_days=90)
        trainer = SignalClassifierTrainer(
            splitter=WalkForwardSplitter(train_days=30, val_days=15, purge_days=1),
            params=LGBMParams(n_estimators=50),
        )
        result = trainer.train(df)
        assert isinstance(result, TrainingResult)
        assert len(result.folds) >= 2
        assert not result.oof_predictions.empty
        assert set(result.oof_predictions.columns) >= {
            "index",
            "timestamp",
            "y_true",
            "y_pred",
            "y_cal",
            "fold",
        }

    def test_auc_above_random(self):
        df = _synthetic_dataset(n_days=120)
        trainer = SignalClassifierTrainer(
            splitter=WalkForwardSplitter(train_days=30, val_days=15, purge_days=1),
            params=LGBMParams(n_estimators=100),
        )
        result = trainer.train(df)
        aucs = [f.auc for f in result.folds if f.auc is not None]
        assert aucs, "expected at least one fold with AUC"
        assert np.mean(aucs) > 0.7

    def test_final_model_fits_all_data(self):
        df = _synthetic_dataset(n_days=90)
        trainer = SignalClassifierTrainer(
            splitter=WalkForwardSplitter(train_days=30, val_days=15, purge_days=1),
            params=LGBMParams(n_estimators=30),
        )
        result = trainer.train(df)
        assert result.final_model is not None
        feature_cols = trainer.feature_columns(df)
        x = df[feature_cols].copy()
        for col in ("strategy_id", "direction"):
            if col in x.columns:
                x[col] = x[col].astype("category")
        proba = result.final_model.predict_proba(x)
        assert proba.shape == (len(df),)

    def test_calibrator_produces_valid_probabilities(self):
        df = _synthetic_dataset(n_days=90)
        trainer = SignalClassifierTrainer(
            splitter=WalkForwardSplitter(train_days=30, val_days=15, purge_days=1),
            params=LGBMParams(n_estimators=50),
        )
        result = trainer.train(df)
        assert result.calibrator is not None
        y_cal = result.oof_predictions["y_cal"].values
        assert ((y_cal >= 0) & (y_cal <= 1)).all()

    def test_feature_importance_covers_features(self):
        df = _synthetic_dataset(n_days=90)
        trainer = SignalClassifierTrainer(
            splitter=WalkForwardSplitter(train_days=30, val_days=15, purge_days=1),
            params=LGBMParams(n_estimators=30),
        )
        result = trainer.train(df)
        assert {"f1", "f2", "noise"} <= set(result.feature_importance_mean.index)

    def test_empty_dataset_raises(self):
        trainer = SignalClassifierTrainer()
        with pytest.raises(ValueError):
            trainer.train(pd.DataFrame())

    def test_missing_label_column_raises(self):
        df = _synthetic_dataset(n_days=30).drop(columns=["label"])
        trainer = SignalClassifierTrainer()
        with pytest.raises(ValueError):
            trainer.train(df)
