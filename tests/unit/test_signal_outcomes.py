"""Tests for signal-outcome enrichment (Edge Discovery Lab, #46).

These functions attach the slicing keys the expectancy analyzer groups on:
time-of-day band, market regime, per-symbol volatility tercile, and an optional
ML score. Pure transforms over the meta-labeled signal table.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.backtesting.regime import MarketRegime
from app.research.signal_outcomes import (
    assign_vol_terciles,
    build_signal_outcomes,
    enrich,
    enrich_ml_score,
    enrich_regime,
    enrich_tod_bucket,
    enrich_vol_tercile,
    symbol_atr_pct,
)


def _base(timestamps, **cols):
    data = {"timestamp": pd.to_datetime(list(timestamps))}
    for k, v in cols.items():
        data[k] = v
    return pd.DataFrame(data)


class TestTodBucket:
    def test_bands(self):
        df = _base(
            [
                "2025-01-02 09:30",
                "2025-01-02 11:00",
                "2025-01-02 13:00",
                "2025-01-02 14:30",
            ]
        )
        out = enrich_tod_bucket(df)
        assert list(out["tod_bucket"]) == [
            "open_drive",
            "morning",
            "midday",
            "power_hour",
        ]

    def test_boundaries_are_left_closed(self):
        df = _base(["2025-01-02 10:00", "2025-01-02 12:00", "2025-01-02 13:30"])
        out = enrich_tod_bucket(df)
        assert list(out["tod_bucket"]) == ["morning", "midday", "power_hour"]

    def test_does_not_mutate_input(self):
        df = _base(["2025-01-02 09:30"])
        enrich_tod_bucket(df)
        assert "tod_bucket" not in df.columns

    def test_utc_aware_timestamps_bucket_by_ist_clock(self):
        # DB candles are stored UTC; 04:00Z = 09:30 IST (open_drive),
        # 08:00Z = 13:30 IST (power_hour). Bucketing must use the IST clock.
        df = _base(["2026-01-02 04:00:00+00:00", "2026-01-02 08:00:00+00:00"])
        out = enrich_tod_bucket(df)
        assert list(out["tod_bucket"]) == ["open_drive", "power_hour"]


class TestRegime:
    def test_maps_entry_date_to_regime(self):
        cal = pd.Series(
            {
                date(2025, 1, 2): MarketRegime.BULL,
                date(2025, 1, 3): MarketRegime.BEAR,
            }
        )
        df = _base(
            ["2025-01-02 09:30", "2025-01-03 10:00", "2025-01-06 11:00"]
        )
        out = enrich_regime(df, cal)
        assert list(out["regime"]) == ["bull", "bear", None]


class TestVolTerciles:
    def test_ranks_symbols_into_thirds(self):
        vol = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0, "F": 6.0}
        terciles = assign_vol_terciles(vol)
        assert terciles == {
            "A": "low",
            "B": "low",
            "C": "mid",
            "D": "mid",
            "E": "high",
            "F": "high",
        }

    def test_three_symbols_one_each(self):
        assert assign_vol_terciles({"A": 1.0, "B": 2.0, "C": 3.0}) == {
            "A": "low",
            "B": "mid",
            "C": "high",
        }

    def test_empty(self):
        assert assign_vol_terciles({}) == {}

    def test_enrich_maps_terciles_onto_rows(self):
        df = _base(
            ["2025-01-02 09:30", "2025-01-02 10:00", "2025-01-02 11:00"],
            symbol=["A", "C", "E"],
        )
        terciles = {"A": "low", "C": "mid", "E": "high"}
        out = enrich_vol_tercile(df, terciles)
        assert list(out["vol_tercile"]) == ["low", "mid", "high"]


class _StubModel:
    """Minimal predict_proba stub — positive-class probability per row."""

    def __init__(self, probs):
        self._probs = probs

    def predict_proba(self, x):
        neg = 1.0 - np.asarray(self._probs)
        return np.column_stack([neg, self._probs])


class _OneDModel:
    """Model returning 1-D P(label=1), like the repo's SignalClassifier."""

    def __init__(self, probs):
        self._probs = probs

    def predict_proba(self, x):
        return np.asarray(self._probs)


class TestMlScore:
    def test_attaches_positive_class_probability(self):
        df = _base(
            ["2025-01-02 09:30", "2025-01-02 10:00"],
            f1=[0.5, 0.9],
            f2=[1.0, 2.0],
        )
        model = _StubModel([0.3, 0.7])
        out = enrich_ml_score(df, model, feature_cols=["f1", "f2"])
        assert list(out["ml_score"]) == [0.3, 0.7]

    def test_accepts_one_dimensional_proba(self):
        df = _base(["2025-01-02 09:30", "2025-01-02 10:00"], f1=[0.5, 0.9])
        model = _OneDModel([0.3, 0.7])
        out = enrich_ml_score(df, model, feature_cols=["f1"])
        assert list(out["ml_score"]) == [0.3, 0.7]


class TestEnrichComposition:
    def test_tod_always_added(self):
        df = _base(["2025-01-02 09:30"], symbol=["A"])
        out = enrich(df)
        assert "tod_bucket" in out.columns
        assert "regime" not in out.columns
        assert "ml_score" not in out.columns

    def test_all_dimensions_when_supplied(self):
        df = _base(
            ["2025-01-02 09:30", "2025-01-03 10:00"],
            symbol=["A", "C"],
            f1=[0.5, 0.9],
        )
        cal = pd.Series(
            {date(2025, 1, 2): MarketRegime.BULL, date(2025, 1, 3): MarketRegime.BEAR}
        )
        out = enrich(
            df,
            regime_calendar=cal,
            vol_terciles={"A": "low", "C": "high"},
            model=_StubModel([0.4, 0.6]),
            feature_cols=["f1"],
        )
        for col in ("tod_bucket", "regime", "vol_tercile", "ml_score"):
            assert col in out.columns

    def test_model_without_feature_cols_skips_score(self):
        df = _base(["2025-01-02 09:30"], symbol=["A"], f1=[0.5])
        out = enrich(df, model=_StubModel([0.4]))
        assert "ml_score" not in out.columns


class TestSymbolAtrPct:
    def test_atr_percent_of_price_over_window(self):
        # TR each bar = 2 (range 2, no gap); mean close = 11 -> 200/11 %.
        candles = pd.DataFrame(
            {
                "high": [11.0, 12.0, 13.0],
                "low": [9.0, 10.0, 11.0],
                "close": [10.0, 11.0, 12.0],
            }
        )
        assert symbol_atr_pct(candles) == pytest.approx(200.0 / 11.0)

    def test_empty_candles_zero(self):
        empty = pd.DataFrame({"high": [], "low": [], "close": []})
        assert symbol_atr_pct(empty) == 0.0


class TestBuildSignalOutcomes:
    def test_empty_candles_returns_empty(self):
        out = build_signal_outcomes({}, strategies=[])
        assert out.empty
