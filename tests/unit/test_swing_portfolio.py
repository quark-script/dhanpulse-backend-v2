"""Tests for the swing portfolio backtester.

Per-trade expectancy ignores capacity: if 40 signals fire the same day but you
can hold 10 positions, you take 10. This simulator walks trades chronologically
under a capital + concurrent-position cap and produces a real equity curve.
"""

import pandas as pd
import pytest

from app.research.swing_portfolio import PortfolioResult, simulate_portfolio


def _trades(rows):
    # rows: list of (symbol, entry, exit, net_return_pct)
    return pd.DataFrame(
        [
            {
                "symbol": s,
                "timestamp": pd.Timestamp(en, tz="Asia/Kolkata"),
                "exit_timestamp": pd.Timestamp(ex, tz="Asia/Kolkata"),
                "net_return_pct": r,
            }
            for s, en, ex, r in rows
        ]
    )


class TestSequential:
    def test_compounds_non_overlapping_trades(self):
        # max_positions=1: each trade uses all capital, compounds.
        trades = _trades(
            [
                ("A", "2024-01-01", "2024-01-05", 10.0),
                ("B", "2024-01-10", "2024-01-15", 10.0),
            ]
        )
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=1)
        assert r.n_taken == 2
        assert r.n_skipped == 0
        assert r.final_equity == pytest.approx(121.0)  # 100*1.1*1.1
        assert r.total_return_pct == pytest.approx(21.0)


class TestCapacity:
    def test_position_cap_skips_excess_concurrent_signals(self):
        # 3 signals open the same day, cap=2 -> one skipped.
        trades = _trades(
            [
                ("A", "2024-01-01", "2024-02-01", 5.0),
                ("B", "2024-01-01", "2024-02-01", 5.0),
                ("C", "2024-01-01", "2024-02-01", 5.0),
            ]
        )
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=2)
        assert r.n_taken == 2
        assert r.n_skipped == 1

    def test_slot_frees_after_exit(self):
        # A holds Jan; B opens Feb after A exits -> both taken at cap=1.
        trades = _trades(
            [
                ("A", "2024-01-01", "2024-01-31", 5.0),
                ("B", "2024-02-01", "2024-02-28", 5.0),
            ]
        )
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=1)
        assert r.n_taken == 2

    def test_no_two_concurrent_positions_in_same_symbol(self):
        trades = _trades(
            [
                ("A", "2024-01-01", "2024-02-01", 5.0),
                ("A", "2024-01-10", "2024-02-10", 5.0),
            ]
        )
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=5)
        assert r.n_taken == 1
        assert r.n_skipped == 1


class TestMetrics:
    def test_max_drawdown_captured(self):
        # up to 110, down to 99 (-10% from peak), back up.
        trades = _trades(
            [
                ("A", "2024-01-01", "2024-01-05", 10.0),
                ("B", "2024-01-06", "2024-01-10", -10.0),
                ("C", "2024-01-11", "2024-01-15", 5.0),
            ]
        )
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=1)
        # peak 110 -> trough 99 -> drawdown = (110-99)/110 = 10%
        assert r.max_drawdown_pct == pytest.approx(10.0, abs=0.01)

    def test_returns_result_type(self):
        trades = _trades([("A", "2024-01-01", "2024-01-05", 1.0)])
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=1)
        assert isinstance(r, PortfolioResult)
        assert r.n_taken == 1

    def test_empty_trades(self):
        r = simulate_portfolio(_trades([]), initial_capital=100.0, max_positions=1)
        assert r.n_taken == 0
        assert r.final_equity == 100.0
        assert r.max_drawdown_pct == 0.0

    def test_daily_equity_curve_emitted(self):
        trades = _trades(
            [
                ("A", "2024-01-01", "2024-01-05", 10.0),
                ("B", "2024-01-10", "2024-01-15", 10.0),
            ]
        )
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=1)
        # daily curve spans the trade window, one point per calendar day, and
        # ends at final equity.
        assert len(r.equity_curve) == len(r.equity_dates)
        assert len(r.equity_curve) >= 14
        assert r.equity_curve[-1] == pytest.approx(r.final_equity)

    def test_cagr_positive_for_growth(self):
        # ~+21% over ~1 year -> CAGR ~21%.
        trades = _trades(
            [
                ("A", "2024-01-01", "2024-06-01", 10.0),
                ("B", "2024-06-02", "2024-12-31", 10.0),
            ]
        )
        r = simulate_portfolio(trades, initial_capital=100.0, max_positions=1)
        assert 15.0 < r.cagr_pct < 25.0
