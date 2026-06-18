"""Tests for the multi-symbol portfolio-level backtester."""

from datetime import datetime, time, timedelta

import pandas as pd

from app.backtesting.portfolio_engine import (
    PortfolioBacktestEngine,
    PortfolioConstraints,
    SymbolSpec,
)
from app.backtesting.position_sizing import ATRBasedSizer, FixedFractionalSizer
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
            default_stop_pct=1.0,
            default_target_pct=2.0,
            latest_entry=time(15, 0),
        )

    def _generate(self, candles, indicators, features):
        close = candles.iloc[-1]["close"]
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


def _make_session(n: int = 30, base: float = 100.0) -> pd.DataFrame:
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    close = [base + i * 0.5 for i in range(n)]
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": [c - 0.1 for c in close],
        "high": [c + 0.3 for c in close],
        "low": [c - 0.3 for c in close],
        "close": close,
        "volume": [10000] * n,
    })


def _max_concurrent_open(trades) -> int:
    events = []
    for t in trades:
        events.append((t.entry_time, 1))
        events.append((t.exit_time, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    running = peak = 0
    for _, delta in events:
        running += delta
        peak = max(peak, running)
    return peak


class TestPortfolioBacktestEngine:
    def test_runs_multiple_symbols_independently(self):
        symbols = [
            SymbolSpec("AAA", _make_session(), AlwaysLongStrategy(), sector="IT"),
            SymbolSpec("BBB", _make_session(base=200.0), AlwaysLongStrategy(), sector="BANK"),
        ]
        engine = PortfolioBacktestEngine(initial_capital=1_000_000.0)
        result = engine.run(symbols)
        assert result.metrics.total_trades >= 2
        assert {t.symbol for t in result.trades} == {"AAA", "BBB"}

    def test_max_total_positions_caps_concurrent_trades(self):
        symbols = [
            SymbolSpec(f"SYM{i}", _make_session(base=100.0 + i), AlwaysLongStrategy(), sector="IT")
            for i in range(5)
        ]
        engine = PortfolioBacktestEngine(
            constraints=PortfolioConstraints(max_total_positions=2),
            initial_capital=1_000_000.0,
        )
        result = engine.run(symbols)
        assert _max_concurrent_open(result.trades) <= 2

    def test_sector_cap_blocks_same_sector_overflow(self):
        symbols = [
            SymbolSpec("A1", _make_session(base=100.0), AlwaysLongStrategy(), sector="IT"),
            SymbolSpec("A2", _make_session(base=101.0), AlwaysLongStrategy(), sector="IT"),
            SymbolSpec("B1", _make_session(base=200.0), AlwaysLongStrategy(), sector="BANK"),
        ]
        engine = PortfolioBacktestEngine(
            constraints=PortfolioConstraints(max_total_positions=10, max_positions_per_sector=1),
            initial_capital=1_000_000.0,
        )
        result = engine.run(symbols)
        it_trades = [t for t in result.trades if t.sector == "IT"]
        assert _max_concurrent_open(it_trades) <= 1
        traded_symbols = {t.symbol for t in result.trades}
        assert "B1" in traded_symbols

    def test_shared_capital_pool_tracked_across_symbols(self):
        symbols = [
            SymbolSpec("AAA", _make_session(), AlwaysLongStrategy(), sector="IT"),
            SymbolSpec("BBB", _make_session(base=200.0), AlwaysLongStrategy(), sector="BANK"),
        ]
        engine = PortfolioBacktestEngine(
            sizer=FixedFractionalSizer(risk_pct=1.0, max_capital_pct=50.0),
            initial_capital=1_000_000.0,
        )
        result = engine.run(symbols)
        assert result.initial_capital == 1_000_000.0
        assert result.final_capital != result.initial_capital

    def test_empty_symbols_returns_empty_result(self):
        engine = PortfolioBacktestEngine(initial_capital=500_000.0)
        result = engine.run([])
        assert result.trades == []
        assert result.final_capital == 500_000.0

    def test_atr_sizer_wired_to_engine_computes_atr_from_window(self):
        symbols = [
            SymbolSpec("AAA", _make_session(), AlwaysLongStrategy(), sector="IT"),
            SymbolSpec("BBB", _make_session(base=200.0), AlwaysLongStrategy(), sector="BANK"),
        ]
        engine = PortfolioBacktestEngine(
            sizer=ATRBasedSizer(risk_pct=1.0, atr_multiple=2.0, max_capital_pct=100.0),
            initial_capital=1_000_000.0,
        )
        result = engine.run(symbols)
        assert result.metrics.total_trades >= 2
        assert any(t.quantity > 1 for t in result.trades)
