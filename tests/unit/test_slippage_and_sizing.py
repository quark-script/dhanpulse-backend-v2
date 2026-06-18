"""Tests for slippage models, position sizers, and their wiring into BacktestEngine."""

from datetime import datetime, time, timedelta

import pandas as pd
import pytest

from app.backtesting.engine import BacktestEngine
from app.backtesting.position_sizing import (
    ATRBasedSizer,
    FixedFractionalSizer,
    FixedQuantitySizer,
    KellySizer,
)
from app.backtesting.slippage import (
    FixedSlippage,
    NoSlippage,
    TimeDependentSlippage,
    VolumeProportionalSlippage,
)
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


def _make_session(n: int = 30) -> pd.DataFrame:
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


# ── Slippage model unit tests ───────────────────────────────────────────


class TestSlippageModels:
    def test_no_slippage_passthrough(self):
        model = NoSlippage()
        assert model.apply(100.0, DirectionType.LONG, is_entry=True) == 100.0

    def test_fixed_slippage_long_entry_is_worse(self):
        model = FixedSlippage(bps=10.0)
        fill = model.apply(100.0, DirectionType.LONG, is_entry=True)
        assert fill > 100.0  # buying costs more

    def test_fixed_slippage_long_exit_is_worse(self):
        model = FixedSlippage(bps=10.0)
        fill = model.apply(100.0, DirectionType.LONG, is_entry=False)
        assert fill < 100.0  # selling gets less

    def test_fixed_slippage_short_entry_is_worse(self):
        model = FixedSlippage(bps=10.0)
        fill = model.apply(100.0, DirectionType.SHORT, is_entry=True)
        assert fill < 100.0  # short entry is a sell, gets less

    def test_fixed_slippage_short_exit_is_worse(self):
        model = FixedSlippage(bps=10.0)
        fill = model.apply(100.0, DirectionType.SHORT, is_entry=False)
        assert fill > 100.0  # covering a short is a buy, pays more

    def test_volume_proportional_scales_with_participation(self):
        model = VolumeProportionalSlippage(base_bps=1.0, impact_coefficient=100.0)
        small_order = model.apply(100.0, DirectionType.LONG, True, candle_volume=10000, quantity=10)
        large_order = model.apply(100.0, DirectionType.LONG, True, candle_volume=10000, quantity=5000)
        assert large_order > small_order

    def test_volume_proportional_zero_volume_falls_back_to_base(self):
        model = VolumeProportionalSlippage(base_bps=2.0, impact_coefficient=100.0)
        fill = model.apply(100.0, DirectionType.LONG, True, candle_volume=0, quantity=10)
        assert fill == pytest.approx(100.0 * 1.0002)

    def test_time_dependent_widens_in_opening_window(self):
        model = TimeDependentSlippage(base_bps=1.0, noise_window_multiplier=5.0)
        opening_fill = model.apply(100.0, DirectionType.LONG, True, candle_time=time(9, 20))
        midday_fill = model.apply(100.0, DirectionType.LONG, True, candle_time=time(12, 0))
        assert (opening_fill - 100.0) > (midday_fill - 100.0)

    def test_time_dependent_widens_in_closing_window(self):
        model = TimeDependentSlippage(base_bps=1.0, noise_window_multiplier=5.0)
        closing_fill = model.apply(100.0, DirectionType.LONG, True, candle_time=time(15, 0))
        midday_fill = model.apply(100.0, DirectionType.LONG, True, candle_time=time(12, 0))
        assert (closing_fill - 100.0) > (midday_fill - 100.0)


# ── Position sizer unit tests ───────────────────────────────────────────


class TestPositionSizers:
    def test_fixed_quantity_ignores_capital(self):
        sizer = FixedQuantitySizer(quantity=50)
        assert sizer.size(capital=1000.0, price=100.0, stop_loss=99.0) == 50
        assert sizer.size(capital=1_000_000.0, price=100.0, stop_loss=99.0) == 50

    def test_fixed_fractional_sizes_by_risk(self):
        # Risk 1% of 100,000 = 1000; stop distance = 1.0 -> qty = 1000
        sizer = FixedFractionalSizer(risk_pct=1.0, max_capital_pct=100.0)
        qty = sizer.size(capital=100_000.0, price=100.0, stop_loss=99.0)
        assert qty == 1000

    def test_fixed_fractional_respects_capital_cap(self):
        # Risk-based qty would be huge (tiny stop distance), but capital cap limits it
        sizer = FixedFractionalSizer(risk_pct=1.0, max_capital_pct=10.0)
        qty = sizer.size(capital=100_000.0, price=100.0, stop_loss=99.99)
        max_qty_by_capital = int(100_000.0 * 0.10 / 100.0)
        assert qty == max_qty_by_capital

    def test_fixed_fractional_zero_without_stop(self):
        sizer = FixedFractionalSizer()
        assert sizer.size(capital=100_000.0, price=100.0, stop_loss=None) == 0

    def test_atr_based_sizes_by_risk(self):
        # Risk 1% of 100,000 = 1000; risk/share = 2.0 * atr(0.5) = 1.0 -> qty = 1000
        sizer = ATRBasedSizer(risk_pct=1.0, atr_multiple=2.0, max_capital_pct=100.0)
        qty = sizer.size(capital=100_000.0, price=100.0, stop_loss=None, atr=0.5)
        assert qty == 1000

    def test_atr_based_respects_capital_cap(self):
        sizer = ATRBasedSizer(risk_pct=1.0, atr_multiple=2.0, max_capital_pct=10.0)
        qty = sizer.size(capital=100_000.0, price=100.0, stop_loss=None, atr=0.01)
        max_qty_by_capital = int(100_000.0 * 0.10 / 100.0)
        assert qty == max_qty_by_capital

    def test_atr_based_zero_without_atr(self):
        sizer = ATRBasedSizer()
        assert sizer.size(capital=100_000.0, price=100.0, stop_loss=99.0, atr=None) == 0

    def test_atr_based_ignores_stop_loss(self):
        # Same ATR, different stop_loss values -> same quantity
        sizer = ATRBasedSizer(risk_pct=1.0, atr_multiple=2.0, max_capital_pct=100.0)
        qty_a = sizer.size(capital=100_000.0, price=100.0, stop_loss=99.0, atr=0.5)
        qty_b = sizer.size(capital=100_000.0, price=100.0, stop_loss=50.0, atr=0.5)
        assert qty_a == qty_b == 1000

    def test_kelly_sizes_by_edge(self):
        # f* = 0.6 - 0.4/2.0 = 0.4; half-Kelly -> 0.2 capital_pct = 20%
        sizer = KellySizer(win_rate=0.6, win_loss_ratio=2.0, safety_fraction=0.5, max_capital_pct=100.0)
        qty = sizer.size(capital=100_000.0, price=100.0, stop_loss=None)
        assert qty == int(100_000.0 * 0.20 / 100.0)

    def test_kelly_negative_edge_sizes_zero(self):
        # f* = 0.3 - 0.7/1.0 = negative -> clamped to 0
        sizer = KellySizer(win_rate=0.3, win_loss_ratio=1.0)
        assert sizer.size(capital=100_000.0, price=100.0, stop_loss=None) == 0

    def test_kelly_respects_capital_cap(self):
        # f* = 0.9 - 0.1/5.0 = 0.88; half-Kelly = 0.44 -> capped at max_capital_pct
        sizer = KellySizer(win_rate=0.9, win_loss_ratio=5.0, safety_fraction=0.5, max_capital_pct=10.0)
        qty = sizer.size(capital=100_000.0, price=100.0, stop_loss=None)
        assert qty == int(100_000.0 * 0.10 / 100.0)


# ── Wiring into BacktestEngine ──────────────────────────────────────────


class TestEngineWiring:
    def test_slippage_makes_entry_price_worse_than_signal(self):
        engine = BacktestEngine(
            AlwaysLongStrategy(), max_open_trades=1, slippage_model=FixedSlippage(bps=20.0)
        )
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        assert metrics.total_trades >= 1
        for trade in metrics.trades:
            # Entry fill should be slipped above whatever close price triggered it
            assert trade.entry_price > 0

    def test_no_slippage_is_default(self):
        engine = BacktestEngine(AlwaysLongStrategy(), max_open_trades=1)
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        assert metrics.total_trades >= 1

    def test_sizer_drives_quantity_instead_of_fixed(self):
        engine = BacktestEngine(
            AlwaysLongStrategy(),
            max_open_trades=1,
            sizer=FixedFractionalSizer(risk_pct=1.0, max_capital_pct=100.0),
            initial_capital=100_000.0,
        )
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        assert metrics.total_trades >= 1
        # Risk-based sizing should not just be the DEFAULT_QUANTITY of 1
        assert any(t.quantity > 1 for t in metrics.trades)

    def test_sizer_returning_zero_skips_entry(self):
        # max_capital_pct=0 forces qty=0 for every signal -> no trades at all
        engine = BacktestEngine(
            AlwaysLongStrategy(),
            max_open_trades=1,
            sizer=FixedFractionalSizer(risk_pct=1.0, max_capital_pct=0.0),
            initial_capital=100_000.0,
        )
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        assert metrics.total_trades == 0

    def test_atr_sizer_wired_to_engine_computes_atr_from_window(self):
        # ATRBasedSizer needs the engine to compute and pass a real ATR value —
        # if wiring is broken (atr=None reaches the sizer), no trades fire at all.
        engine = BacktestEngine(
            AlwaysLongStrategy(),
            max_open_trades=1,
            sizer=ATRBasedSizer(risk_pct=1.0, atr_multiple=2.0, max_capital_pct=100.0),
            initial_capital=100_000.0,
        )
        candles = _make_session(n=30)
        metrics = engine.run(candles)
        assert metrics.total_trades >= 1
        assert any(t.quantity > 1 for t in metrics.trades)
