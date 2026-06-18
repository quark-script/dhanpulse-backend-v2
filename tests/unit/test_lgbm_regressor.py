"""Tests for the LightGBM signal regressor wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from app.ml.models.lgbm_regressor import LGBMRegressorParams, SignalRegressor

if TYPE_CHECKING:
    from pathlib import Path


def _linear_returns(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = 0.5 * x["f1"] - 0.3 * x["f2"] + rng.normal(scale=0.05, size=n)
    return x, y


class TestSignalRegressor:
    def test_fit_predict_shape(self):
        x, y = _linear_returns()
        model = SignalRegressor(params=LGBMRegressorParams(n_estimators=50)).fit(x, y)
        preds = model.predict(x)
        assert preds.shape == (len(x),)

    def test_predictions_correlate_with_target_on_linear_data(self):
        x, y = _linear_returns()
        model = SignalRegressor(params=LGBMRegressorParams(n_estimators=100)).fit(x, y)
        preds = model.predict(x)
        corr = np.corrcoef(preds, y.values)[0, 1]
        assert corr > 0.8

    def test_deterministic_with_same_seed(self):
        x, y = _linear_returns()
        a = SignalRegressor(params=LGBMRegressorParams(n_estimators=50, random_state=13)).fit(x, y)
        b = SignalRegressor(params=LGBMRegressorParams(n_estimators=50, random_state=13)).fit(x, y)
        np.testing.assert_allclose(a.predict(x), b.predict(x))

    def test_predict_before_fit_raises(self):
        model = SignalRegressor()
        with pytest.raises(RuntimeError):
            model.predict(pd.DataFrame({"f1": [0.0]}))

    def test_missing_feature_at_predict_raises(self):
        x, y = _linear_returns()
        model = SignalRegressor(params=LGBMRegressorParams(n_estimators=20)).fit(x, y)
        with pytest.raises(ValueError):
            model.predict(x.drop(columns=["noise"]))

    def test_feature_importance_returns_all_features(self):
        x, y = _linear_returns()
        model = SignalRegressor(params=LGBMRegressorParams(n_estimators=50)).fit(x, y)
        imp = model.feature_importance()
        assert set(imp.index) == set(x.columns)

    def test_save_and_load_roundtrip(self, tmp_path: Path):
        x, y = _linear_returns()
        model = SignalRegressor(params=LGBMRegressorParams(n_estimators=40)).fit(x, y)
        path = tmp_path / "model.joblib"
        model.save(path)
        loaded = SignalRegressor.load(path)
        np.testing.assert_allclose(model.predict(x), loaded.predict(x))
