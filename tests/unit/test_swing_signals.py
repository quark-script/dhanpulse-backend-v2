"""Tests for swing signal rules. Fixtures are hand-constructed so each rule's
firing bar is known in advance."""

import numpy as np
import pandas as pd

from app.strategies.swing.signals import (
    BREAKOUT,
    MOMENTUM,
    PULLBACK,
    breakout_signals,
    momentum_signals,
    pullback_signals,
)


def _daily(closes, volumes=None, start="2024-01-01"):
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    ts = pd.bdate_range(start, periods=n, tz="Asia/Kolkata")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": volumes if volumes is not None else np.full(n, 10_000),
        }
    )


class TestRulesConstants:
    def test_ids_and_params(self):
        assert PULLBACK.strategy_id == "swing_pullback"
        assert PULLBACK.time_stop_days == 10
        assert BREAKOUT.atr_trail_mult == 2.0
        assert MOMENTUM.time_stop_days is None


class TestPullback:
    def test_entry_fires_on_dip_in_uptrend(self):
        # 210 days rising 0.2%/day (above its 200-DMA), then 3 hard down days
        # (RSI(2) pins near 0 while price is still above the long-run mean).
        up = [100 * 1.002**i for i in range(210)]
        dip = [up[-1] * 0.99, up[-1] * 0.98, up[-1] * 0.97]
        daily = _daily(up + dip)
        sig = pullback_signals(daily)
        assert bool(sig["entry"].iloc[-1])
        assert not sig["entry"].iloc[:200].any()  # warmup: no entries

    def test_no_entry_below_200dma(self):
        down = [100 * 0.998**i for i in range(210)] + [50.0, 49.0, 48.0]
        sig = pullback_signals(_daily(down))
        assert not sig["entry"].any()

    def test_exit_signal_when_close_above_5dma(self):
        flat_then_pop = [100.0] * 20 + [110.0]
        sig = pullback_signals(_daily(flat_then_pop))
        assert bool(sig["exit_signal"].iloc[-1])


class TestBreakout:
    def test_entry_on_252d_high_with_volume(self):
        base = list(np.linspace(100, 105, 251))
        closes = [*base, 120.0]  # clears prior 250-day high
        volumes = [*([10_000] * 251), 30_000]  # 3x the 20-day average
        sig = breakout_signals(_daily(closes, volumes))
        assert bool(sig["entry"].iloc[-1])

    def test_no_entry_without_volume_confirmation(self):
        base = list(np.linspace(100, 105, 251))
        sig = breakout_signals(_daily([*base, 120.0]))  # flat volume
        assert not sig["entry"].iloc[-1]

    def test_no_exit_signal_column_fires(self):
        sig = breakout_signals(_daily(list(np.linspace(100, 120, 260))))
        assert not sig["exit_signal"].any()  # exits are trail/time only


class TestMomentum:
    def _universe(self):
        n = 140
        strong = [100 * 1.004**i for i in range(n)]  # ~+75% over window
        weak = [100 * 0.999**i for i in range(n)]
        flat = [100.0] * n
        return {
            "STRONG": _daily(strong),
            "WEAK": _daily(weak),
            "FLAT": _daily(flat),
        }

    def test_top_n_enters_on_rebalance_day_only(self):
        sigs = momentum_signals(self._universe(), top_n=1, hold_rank=2)
        strong = sigs["STRONG"]
        assert strong["entry"].any()
        # entries only on last-trading-day-of-week rows
        ts = pd.to_datetime(self._universe()["STRONG"]["timestamp"])
        week = ts.dt.isocalendar().week.to_numpy()
        is_rebalance = np.append(week[1:] != week[:-1], True)
        assert not strong.loc[~is_rebalance, "entry"].any()

    def test_weak_symbol_gets_exit_not_entry(self):
        sigs = momentum_signals(self._universe(), top_n=1, hold_rank=2)
        assert not sigs["WEAK"]["entry"].any()
        assert sigs["WEAK"]["exit_signal"].any()

    def test_shapes_align_to_each_symbol_frame(self):
        uni = self._universe()
        sigs = momentum_signals(uni)
        for sym, df in uni.items():
            assert len(sigs[sym]) == len(df)
            assert list(sigs[sym].columns) == ["entry", "exit_signal"]
