"""Tests for the CatBoost signal classifier wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from app.ml.models.catboost_classifier import CatBoostParams, SignalClassifierCatBoost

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


class TestSignalClassifierCatBoost:
    def test_fit_predict_proba_shape(self):
        x, y = _linearly_separable()
        model = SignalClassifierCatBoost(params=CatBoostParams(n_estimators=50)).fit(x, y)
        proba = model.predict_proba(x)
        assert proba.shape == (len(x),)
        assert ((proba >= 0) & (proba <= 1)).all()

    def test_accuracy_above_random_on_separable_data(self):
        x, y = _linearly_separable()
        model = SignalClassifierCatBoost(params=CatBoostParams(n_estimators=100)).fit(x, y)
        preds = model.predict(x)
        accuracy = (preds == y.values).mean()
        assert accuracy > 0.85

    def test_deterministic_with_same_seed(self):
        x, y = _linearly_separable()
        a = SignalClassifierCatBoost(
            params=CatBoostParams(n_estimators=50, random_state=13)
        ).fit(x, y)
        b = SignalClassifierCatBoost(
            params=CatBoostParams(n_estimators=50, random_state=13)
        ).fit(x, y)
        np.testing.assert_allclose(a.predict_proba(x), b.predict_proba(x))

    def test_predict_before_fit_raises(self):
        model = SignalClassifierCatBoost()
        with pytest.raises(RuntimeError):
            model.predict_proba(pd.DataFrame({"f1": [0.0]}))

    def test_missing_feature_at_predict_raises(self):
        x, y = _linearly_separable()
        model = SignalClassifierCatBoost(params=CatBoostParams(n_estimators=20)).fit(x, y)
        with pytest.raises(ValueError):
            model.predict_proba(x.drop(columns=["noise"]))

    def test_feature_importance_returns_all_features(self):
        x, y = _linearly_separable()
        model = SignalClassifierCatBoost(params=CatBoostParams(n_estimators=50)).fit(x, y)
        imp = model.feature_importance()
        assert set(imp.index) == set(x.columns)

    def test_handles_categorical_feature(self):
        x, y = _linearly_separable()
        x = x.copy()
        x["cat"] = pd.Series(["a", "b"] * (len(x) // 2)).astype("category")
        model = SignalClassifierCatBoost(params=CatBoostParams(n_estimators=50)).fit(x, y)
        proba = model.predict_proba(x)
        assert proba.shape == (len(x),)

    def test_save_and_load_roundtrip(self, tmp_path: Path):
        x, y = _linearly_separable()
        model = SignalClassifierCatBoost(params=CatBoostParams(n_estimators=40)).fit(x, y)
        path = tmp_path / "model.joblib"
        model.save(path)
        loaded = SignalClassifierCatBoost.load(path)
        np.testing.assert_allclose(model.predict_proba(x), loaded.predict_proba(x))
