"""Tests for the signal-level ML dataset builder."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig
from app.features.registry import FeatureRegistry
from app.ml.dataset.signal_dataset import (
    META_COLUMNS,
    SignalDatasetBuilder,
    SignalDatasetConfig,
)
from app.strategies.base import BaseStrategy


class _EveryCandleLong(BaseStrategy):
    """Emits a LONG signal on every candle with small stop and wide target."""

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name="EveryCandleLong",
            warmup_candles=5,
        )

    def _generate(self, candles, indicators, features):
        last = candles.iloc[-1]
        close = float(last["close"])
        return [
            Signal(
                stock_id="",
                symbol="",
                direction=DirectionType.LONG,
                strategy_id=StrategyId.ORB,
                entry_price=close,
                stop_loss=close * 0.995,
                target_price=close * 1.01,
                conviction=1.0,
            )
        ]


class _PassThroughFeature:
    name = "passthrough"
    columns = ("price_level",)

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"price_level": candles["close"].astype(float).values},
            index=candles.index,
        )


def _make_candles(days: int = 3) -> pd.DataFrame:
    """Produce N trading days of 5-min candles with mild drift."""
    np.random.seed(7)
    rows: list[dict[str, object]] = []
    price = 100.0
    start = datetime(2026, 1, 5, 9, 15)
    for day in range(days):
        day_date = start + timedelta(days=day)
        if day_date.weekday() >= 5:
            continue
        for minute in range(0, 75 * 5, 5):
            ts = day_date + timedelta(minutes=minute)
            drift = np.random.randn() * 0.05
            price += drift
            rows.append(
                {
                    "timestamp": ts,
                    "open": price,
                    "high": price + abs(np.random.randn() * 0.1),
                    "low": price - abs(np.random.randn() * 0.1),
                    "close": price,
                    "volume": int(np.random.randint(1000, 10_000)),
                }
            )
    df = pd.DataFrame(rows)
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df


def _registry() -> FeatureRegistry:
    reg = FeatureRegistry()
    reg.register(_PassThroughFeature())
    return reg


class TestSignalDatasetBuilder:
    def test_produces_one_row_per_trade(self):
        candles = _make_candles(days=2)
        builder = SignalDatasetBuilder(
            strategies=[_EveryCandleLong()],
            feature_registry=_registry(),
        )
        df = builder.build(candles, symbol="TEST", stock_id="TEST")
        assert not df.empty
        assert (df["strategy_id"] == "orb").all()
        assert df["label"].isin([0, 1]).all()

    def test_all_meta_columns_present(self):
        candles = _make_candles(days=2)
        builder = SignalDatasetBuilder(
            strategies=[_EveryCandleLong()],
            feature_registry=_registry(),
        )
        df = builder.build(candles, symbol="TEST", stock_id="TEST")
        for col in META_COLUMNS:
            assert col in df.columns, f"missing meta column {col}"
        assert "price_level" in df.columns

    def test_label_matches_net_return(self):
        candles = _make_candles(days=2)
        cfg = SignalDatasetConfig(min_profit_pct=0.0)
        builder = SignalDatasetBuilder(
            strategies=[_EveryCandleLong()],
            feature_registry=_registry(),
            config=cfg,
        )
        df = builder.build(candles, symbol="TEST", stock_id="TEST")
        expected = (df["net_return_pct"] > 0.0).astype(int)
        pd.testing.assert_series_equal(
            df["label"].astype(int), expected, check_names=False
        )

    def test_empty_candles_returns_empty(self):
        builder = SignalDatasetBuilder(
            strategies=[_EveryCandleLong()],
            feature_registry=_registry(),
        )
        df = builder.build(pd.DataFrame())
        assert df.empty

    def test_multi_symbol_concatenates(self):
        candles = _make_candles(days=2)
        builder = SignalDatasetBuilder(
            strategies=[_EveryCandleLong()],
            feature_registry=_registry(),
        )
        combined = builder.build_from_multiple({"A": candles, "B": candles})
        assert set(combined["stock_id"].unique()) == {"A", "B"}
