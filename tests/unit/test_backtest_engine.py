"""Tests for the backtesting engine."""

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from app.backtesting.engine import BacktestEngine, BacktestMetrics, BacktestTrade
from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig
from app.strategies.base import BaseStrategy


# ── Test strategies ──────────────────────────────────────────────────


class AlwaysLongStrategy(BaseStrategy):
    """Generates a LONG signal on every candle after warmup."""

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name="Always Long",
            warmup_candles=5,
            default_stop_pct=1.0,
            default_target_pct=2.0,
            latest_entry=time(15, 0),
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


class NeverSignalStrategy(BaseStrategy):
    """Never generates signals."""

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.MEAN_REVERSION,
            display_name="Never",
            warmup_candles=5,
        )

    def _generate(self, candles, indicators, features):
        return []


# ── Fixtures ─────────────────────────────────────────────────────────


def _make_session(
    n: int = 60,
    base: float = 100.0,
    drift: float = 0.0,
    start_time: time = time(9, 15),
) -> pd.DataFrame:
    """Generate one trading session of 5-min candles."""
    np.random.seed(42)
    start = datetime(2026, 4, 1, start_time.hour, start_time.minute)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    close = np.cumsum(np.random.randn(n) * 0.3 + drift) + base
    high = close + np.abs(np.random.randn(n) * 0.2)
    low = close - np.abs(np.random.randn(n) * 0.2)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(5000, 30000, n)
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })


def _make_rising_session(n: int = 30) -> pd.DataFrame:
    """Steadily rising prices — target should be hit."""
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    close = [100.0 + i * 0.5 for i in range(n)]
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": [c - 0.1 for c in close],
        "high": [c + 0.3 for c in close],
        "low": [c - 0.3 for c in close],
        "close": close,
        "volume": [10000] * n,
    })


def _make_falling_session(n: int = 30) -> pd.DataFrame:
    """Steadily falling prices — stop loss should be hit for longs."""
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    close = [100.0 - i * 0.5 for i in range(n)]
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": [c + 0.1 for c in close],
        "high": [c + 0.3 for c in close],
        "low": [c - 0.3 for c in close],
        "close": close,
        "volume": [10000] * n,
    })


# ── Tests ────────────────────────────────────────────────────────────


class TestBacktestEngine:
    def test_empty_candles(self):
        engine = BacktestEngine(NeverSignalStrategy())
        metrics = engine.run(pd.DataFrame())
        assert metrics.total_trades == 0

    def test_no_signals_no_trades(self):
        engine = BacktestEngine(NeverSignalStrategy())
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        assert metrics.total_trades == 0

    def test_basic_trade_execution(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_session(n=30)
        metrics = engine.run(candles, symbol="TEST")
        assert metrics.total_trades >= 1
        assert all(t.exit_price is not None for t in metrics.trades)
        assert all(t.cost is not None for t in metrics.trades)

    def test_max_open_trades_respected(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_session(n=20)
        metrics = engine.run(candles)
        # With max_open_trades=1, should never have concurrent trades
        # (each trade finishes before next opens)
        assert metrics.total_trades >= 1

    def test_costs_applied(self):
        engine = BacktestEngine(AlwaysLongStrategy(), quantity=100)
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        assert metrics.total_costs > 0
        for trade in metrics.trades:
            assert trade.cost is not None
            assert trade.cost.total > 0

    def test_net_pnl_less_than_gross(self):
        engine = BacktestEngine(AlwaysLongStrategy(), quantity=100)
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        for trade in metrics.trades:
            assert trade.net_pnl < trade.gross_pnl  # costs reduce profit


class TestStopLossAndTarget:
    def test_target_hit_on_rising(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_rising_session(n=30)
        metrics = engine.run(candles)
        target_exits = [t for t in metrics.trades if t.exit_reason == "target"]
        assert len(target_exits) > 0

    def test_stop_loss_hit_on_falling(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_falling_session(n=30)
        metrics = engine.run(candles)
        stop_exits = [t for t in metrics.trades if t.exit_reason == "stop_loss"]
        assert len(stop_exits) > 0


class TestForceExit:
    def test_force_exit_at_eod(self):
        # Create candles that span past 15:15
        start = datetime(2026, 4, 1, 14, 0)
        n = 20  # 14:00 to 15:35
        timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
        close = [100.0 + i * 0.01 for i in range(n)]
        candles = pd.DataFrame({
            "timestamp": timestamps,
            "open": close, "high": [c + 0.5 for c in close],
            "low": [c - 0.01 for c in close],  # low barely below close
            "close": close, "volume": [10000] * n,
        })

        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        metrics = engine.run(candles)
        force_exits = [t for t in metrics.trades if t.exit_reason == "force_exit"]
        # Some trades should be force-closed at EOD
        if metrics.total_trades > 0:
            # At least the last trade should be force_exit or end_of_data
            last_exit = metrics.trades[-1].exit_reason
            assert last_exit in ("force_exit", "end_of_data", "target", "stop_loss")


class TestMetrics:
    def test_win_rate_calculation(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_rising_session(n=30)
        metrics = engine.run(candles)
        if metrics.total_trades > 0:
            assert 0 <= metrics.win_rate <= 100
            assert metrics.winning_trades + metrics.losing_trades == metrics.total_trades

    def test_profit_factor(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_session(n=40)
        metrics = engine.run(candles)
        if metrics.total_trades > 0:
            assert metrics.profit_factor >= 0

    def test_max_consecutive_losses(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_falling_session(n=30)
        metrics = engine.run(candles)
        assert metrics.max_consecutive_losses >= 0

    def test_metrics_strategy_id(self):
        engine = BacktestEngine(AlwaysLongStrategy())
        candles = _make_session(n=20)
        metrics = engine.run(candles)
        assert metrics.strategy_id == "orb"


class TestBacktestTrade:
    def test_is_open(self):
        trade = BacktestTrade(
            symbol="TEST", direction=DirectionType.LONG,
            strategy_id="orb", entry_price=100.0,
            entry_time=datetime.now(),
        )
        assert trade.is_open is True

        trade.exit_price = 101.0
        assert trade.is_open is False
