"""Tests for the daily swing simulator.

The three cheats this simulator must be immune to:
  1. same-bar fills (signal on close t filled at close t)
  2. stops filled at the stop price through a gap
  3. intraday cost model sneaking into delivery labels
"""

import numpy as np
import pandas as pd
import pytest

from app.research.swing_sim import POSITION_VALUE, simulate_symbol
from app.strategies.swing.signals import SwingRules

NO_STOPS = SwingRules("test", time_stop_days=None, atr_trail_mult=None)


def _daily(opens, closes, lows=None, start="2024-01-01"):
    n = len(closes)
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes, dtype=float)
    lows = (
        np.asarray(lows, dtype=float)
        if lows is not None
        else np.minimum(opens, closes) - 0.5
    )
    highs = np.maximum(opens, closes) + 0.5
    return pd.DataFrame(
        {
            "timestamp": pd.bdate_range(start, periods=n, tz="Asia/Kolkata"),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 10_000),
        }
    )


def _signals(n, entries=(), exits=()):
    entry = np.zeros(n, dtype=bool)
    exit_ = np.zeros(n, dtype=bool)
    entry[list(entries)] = True
    exit_[list(exits)] = True
    return pd.DataFrame({"entry": entry, "exit_signal": exit_})


class TestFills:
    def test_entry_fills_next_open_not_signal_close(self):
        daily = _daily(opens=[100, 105, 106, 107], closes=[101, 105.5, 106.5, 107.5])
        trades = simulate_symbol(daily, _signals(4, entries=[0], exits=[2]), NO_STOPS, "X")
        assert len(trades) == 1
        assert trades[0]["entry_price"] == 105.0  # open of t+1, NOT close 101
        assert trades[0]["exit_price"] == 107.0  # exit signal day 2 -> open of day 3
        assert trades[0]["exit_reason"] == "signal"

    def test_no_reentry_while_holding(self):
        daily = _daily(opens=[100] * 6, closes=[100] * 6)
        trades = simulate_symbol(
            daily, _signals(6, entries=[0, 1, 2], exits=[4]), NO_STOPS, "X"
        )
        assert len(trades) == 1

    def test_open_position_closed_at_last_close(self):
        daily = _daily(opens=[100, 102, 103], closes=[101, 102.5, 110])
        trades = simulate_symbol(daily, _signals(3, entries=[0]), NO_STOPS, "X")
        assert trades[0]["exit_price"] == 110.0
        assert trades[0]["exit_reason"] == "end_of_data"


class TestTimeStop:
    def test_exits_after_n_days_held(self):
        rules = SwingRules("test", time_stop_days=2, atr_trail_mult=None)
        daily = _daily(opens=[100, 100, 100, 100, 130, 140], closes=[100] * 6)
        trades = simulate_symbol(daily, _signals(6, entries=[0]), rules, "X")
        # fill day 1; held 2 days at close of day 3 -> exit open day 4 = 130
        assert trades[0]["exit_price"] == 130.0
        assert trades[0]["exit_reason"] == "time"
        assert trades[0]["holding_days"] == 3


class TestTrailingStop:
    def _trending_daily(self):
        # 30 warm bars for ATR, then entry, rise, and a crash through the trail.
        n = 40
        opens = np.full(n, 100.0)
        closes = np.full(n, 100.0)
        lows = np.full(n, 99.0)
        closes[32:36] = [110, 115, 118, 120]  # run-up while holding
        opens[32:36] = [109, 114, 117, 119]
        lows[32:36] = [108, 113, 116, 118]
        opens[36] = 119.0
        closes[36] = 100.0
        lows[36] = 99.0  # crashes through the trail
        return _daily(opens, closes, lows)

    def test_intraday_hit_fills_at_trail_level(self):
        rules = SwingRules("test", time_stop_days=None, atr_trail_mult=2.0)
        daily = self._trending_daily()
        trades = simulate_symbol(daily, _signals(40, entries=[30]), rules, "X")
        assert trades[0]["exit_reason"] == "trail"
        # trail = highest close since entry - 2*ATR(prev day); must be < 119
        assert trades[0]["exit_price"] < 119.0

    def test_gap_through_trail_fills_at_open(self):
        rules = SwingRules("test", time_stop_days=None, atr_trail_mult=2.0)
        daily = self._trending_daily()
        daily.loc[36, "open"] = 90.0  # gaps far below any trail level
        daily.loc[36, "low"] = 89.0
        trades = simulate_symbol(daily, _signals(40, entries=[30]), rules, "X")
        assert trades[0]["exit_reason"] == "trail_gap"
        assert trades[0]["exit_price"] == 90.0  # actual open, not the trail price


class TestCosts:
    def test_net_return_uses_delivery_costs(self):
        # flat trade: gross 0, net == -delivery cost (~0.26% at 50k), NOT ~0.08% intraday
        daily = _daily(opens=[100, 100, 100, 100], closes=[100] * 4)
        trades = simulate_symbol(daily, _signals(4, entries=[0], exits=[1]), NO_STOPS, "X")
        assert trades[0]["gross_return_pct"] == pytest.approx(0.0)
        assert trades[0]["net_return_pct"] == pytest.approx(-0.26, abs=0.02)

    def test_position_value_constant(self):
        assert POSITION_VALUE == 50_000.0

    def test_row_schema(self):
        daily = _daily(opens=[100, 100, 100, 100], closes=[100] * 4)
        row = simulate_symbol(daily, _signals(4, entries=[0], exits=[1]), NO_STOPS, "X")[0]
        assert row["strategy_id"] == "test"
        assert row["symbol"] == "X"
        assert row["direction"] == "long"
        for key in ("timestamp", "exit_timestamp", "holding_days", "atr_pct"):
            assert key in row
