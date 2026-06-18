"""Tests for the multi-model ensemble classifier."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from app.ml.models.catboost_classifier import CatBoostParams, SignalClassifierCatBoost
from app.ml.models.ensemble_classifier import EnsembleClassifier
from app.ml.models.lgbm_classifier import LGBMParams, SignalClassifier
from app.ml.models.xgb_classifier import SignalClassifierXGB, XGBParams

if TYPE_CHECKING:
    from pathlib import Path


def _linearly_separable(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    score = 1.5 * x["f1"] - 0.8 * x["f2"]
    y = (score > 0).astype(int)
    return x, y


def _build_ensemble(mode: str = "average") -> EnsembleClassifier:
    return EnsembleClassifier(
        models=[
            SignalClassifier(params=LGBMParams(n_estimators=50)),
            SignalClassifierXGB(params=XGBParams(n_estimators=50)),
            SignalClassifierCatBoost(params=CatBoostParams(n_estimators=50)),
        ],
        mode=mode,
    )


class TestEnsembleClassifier:
    def test_fit_predict_proba_shape(self):
        x, y = _linearly_separable()
        model = _build_ensemble().fit(x, y)
        proba = model.predict_proba(x)
        assert proba.shape == (len(x),)
        assert ((proba >= 0) & (proba <= 1)).all()

    def test_accuracy_above_random_on_separable_data(self):
        x, y = _linearly_separable()
        model = _build_ensemble().fit(x, y)
        preds = model.predict(x)
        accuracy = (preds == y.values).mean()
        assert accuracy > 0.85

    def test_vote_mode_produces_valid_predictions(self):
        x, y = _linearly_separable()
        model = _build_ensemble(mode="vote").fit(x, y)
        preds = model.predict(x)
        accuracy = (preds == y.values).mean()
        assert accuracy > 0.8

    def test_predict_before_fit_raises(self):
        model = _build_ensemble()
        with pytest.raises(RuntimeError):
            model.predict_proba(pd.DataFrame({"f1": [0.0]}))

    def test_empty_models_raises_on_fit(self):
        x, y = _linearly_separable()
        with pytest.raises(ValueError):
            EnsembleClassifier(models=[]).fit(x, y)

    def test_feature_importance_returns_all_features(self):
        x, y = _linearly_separable()
        model = _build_ensemble().fit(x, y)
        imp = model.feature_importance()
        assert set(imp.index) == set(x.columns)

    def test_save_and_load_roundtrip(self, tmp_path: Path):
        x, y = _linearly_separable()
        model = _build_ensemble().fit(x, y)
        path = tmp_path / "ensemble.joblib"
        model.save(path)
        loaded = EnsembleClassifier.load(path)
        np.testing.assert_allclose(model.predict_proba(x), loaded.predict_proba(x))
