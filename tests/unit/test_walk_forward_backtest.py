"""Tests for walk-forward backtesting."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.backtesting.walk_forward import WalkForwardBacktester, WalkForwardResult
from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig
from app.strategies.base import BaseStrategy


class AlwaysLongStrategy(BaseStrategy):
    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name="Always Long",
            warmup_candles=5,
        )

    def _generate(self, candles, indicators, features):
        last = candles.iloc[-1]
        close = last["close"]
        return [
            Signal(
                stock_id="", symbol="",
                direction=DirectionType.LONG,
                strategy_id=StrategyId.ORB,
                entry_price=close,
                stop_loss=close * 0.99,
                target_price=close * 1.02,
                conviction=5.0,
            )
        ]


def _make_multiday_candles(days: int = 60) -> pd.DataFrame:
    """Generate multiple days of 5-min candles (75 candles/day, 9:15-15:30)."""
    np.random.seed(42)
    candles_per_day = 75
    all_rows = []
    base_price = 100.0

    for day in range(days):
        date = datetime(2026, 1, 2) + timedelta(days=day)
        # Skip weekends
        if date.weekday() >= 5:
            continue
        for c in range(candles_per_day):
            ts = datetime(date.year, date.month, date.day, 9, 15) + timedelta(minutes=5 * c)
            noise = np.random.randn() * 0.3
            base_price += noise * 0.01  # slow drift
            close = base_price + noise
            all_rows.append({
                "timestamp": ts,
                "open": close + np.random.randn() * 0.1,
                "high": close + abs(np.random.randn() * 0.2),
                "low": close - abs(np.random.randn() * 0.2),
                "close": close,
                "volume": int(np.random.randint(5000, 30000)),
            })

    df = pd.DataFrame(all_rows)
    # Fix OHLC relationships
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df


class TestWalkForwardBacktester:
    def test_basic_walk_forward(self):
        candles = _make_multiday_candles(days=60)
        strategy = AlwaysLongStrategy()
        wf = WalkForwardBacktester(
            strategy,
            train_days=20,
            val_days=10,
            purge_days=1,
        )
        result = wf.run(candles, symbol="TEST")
        assert isinstance(result, WalkForwardResult)
        assert result.n_folds >= 1
        assert result.strategy_id == "orb"

    def test_short_data_no_folds(self):
        # Only 5 days of data — not enough for 20+10 day splits
        candles = _make_multiday_candles(days=5)
        strategy = AlwaysLongStrategy()
        wf = WalkForwardBacktester(strategy, train_days=20, val_days=10)
        result = wf.run(candles)
        assert result.n_folds == 0
        assert result.total_trades == 0

    def test_metrics_aggregated(self):
        candles = _make_multiday_candles(days=60)
        strategy = AlwaysLongStrategy()
        wf = WalkForwardBacktester(strategy, train_days=15, val_days=10)
        result = wf.run(candles)
        if result.n_folds > 0:
            assert result.total_trades >= 0
            assert len(result.fold_metrics) == result.n_folds

    def test_summary_string(self):
        candles = _make_multiday_candles(days=60)
        strategy = AlwaysLongStrategy()
        wf = WalkForwardBacktester(strategy, train_days=15, val_days=10)
        result = wf.run(candles)
        summary = result.summary()
        assert "Walk-Forward" in summary
        assert "orb" in summary


class TestWalkForwardResult:
    def test_empty_result(self):
        result = WalkForwardResult(strategy_id="test")
        assert result.n_folds == 0
        assert result.total_trades == 0
        assert "test" in result.summary()
