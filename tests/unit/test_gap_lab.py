"""Tests for the overnight-gap intraday screen."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.labels.cost_model import calculate_trade_cost
from app.research.gap_lab import (
    GapConfig,
    gap_trades,
    return_decomposition,
    year_consistency,
)

IDX = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
NO_SLIP = GapConfig(slippage_pct_per_side=0.0)


def _panel(**cols):
    return pd.DataFrame(cols, index=IDX, dtype=float)


def _flat_nifty():
    s = pd.Series([20_000.0] * 3, index=IDX)
    return s, s


class TestGapTrades:
    def test_gap_up_fade_is_short_follow_is_long(self):
        # day 2 gaps +2% (100 -> 102) and closes 101: fade earns ~+0.98%
        opens = _panel(A=[100, 102, 101])
        closes = _panel(A=[100, 101, 101])
        no, nc = _flat_nifty()

        t = gap_trades(opens, closes, no, nc, config=NO_SLIP)

        fade = t[t.strategy_id == "gap_fade"].iloc[0]
        follow = t[t.strategy_id == "gap_follow"].iloc[0]
        intraday = (101 / 102 - 1) * 100
        assert fade["gap_pct"] == pytest.approx(2.0)
        assert fade["gross_return_pct"] == pytest.approx(-intraday)
        assert follow["gross_return_pct"] == pytest.approx(intraday)
        cost = calculate_trade_cost(102, 50_000 // 102).total_pct
        assert fade["net_return_pct"] == pytest.approx(-intraday - cost)

    def test_small_and_corporate_action_gaps_excluded(self):
        # +0.2% gap (too small) then -50% "gap" (a 1:2 split)
        opens = _panel(A=[100, 100.2, 50])
        closes = _panel(A=[100, 100, 50])
        no, nc = _flat_nifty()
        assert gap_trades(opens, closes, no, nc).empty

    def test_slippage_charged_both_sides(self):
        opens = _panel(A=[100, 102, 101])
        closes = _panel(A=[100, 101, 101])
        no, nc = _flat_nifty()
        free = gap_trades(opens, closes, no, nc, config=NO_SLIP)
        paid = gap_trades(
            opens, closes, no, nc, config=GapConfig(slippage_pct_per_side=0.05)
        )
        diff = free["net_return_pct"] - paid["net_return_pct"]
        assert np.allclose(diff, 0.10)

    def test_membership_mask_excludes_non_members(self):
        opens = _panel(A=[100, 102, 101], B=[100, 103, 101])
        closes = _panel(A=[100, 101, 101], B=[100, 101, 101])
        no, nc = _flat_nifty()
        mask = pd.DataFrame({"A": [True] * 3, "B": [False] * 3}, index=IDX)

        t = gap_trades(opens, closes, no, nc, membership=mask)

        assert set(t["symbol"]) == {"A"}

    def test_market_vs_idiosyncratic_gap(self):
        opens = _panel(A=[100, 102, 101], B=[100, 102, 101])
        closes = _panel(A=[100, 101, 101], B=[100, 101, 101])
        nc = pd.Series([20_000.0, 20_000.0, 20_000.0], index=IDX)
        no = pd.Series([20_000.0, 20_300.0, 20_000.0], index=IDX)  # NIFTY +1.5% gap
        t = gap_trades(opens, closes, no, nc)
        assert set(t["gap_type"]) == {"market"}

        no_flat = pd.Series([20_000.0] * 3, index=IDX)
        t2 = gap_trades(opens, closes, no_flat, nc)
        assert set(t2["gap_type"]) == {"idiosyncratic"}

    def test_regime_is_prior_day_not_same_day(self):
        opens = _panel(A=[100, 102, 101])
        closes = _panel(A=[100, 101, 101])
        no, nc = _flat_nifty()
        regimes = {date(2024, 1, 1): "bull", date(2024, 1, 2): "bear"}

        t = gap_trades(opens, closes, no, nc, regime_by_date=regimes)

        # gap day is 2024-01-02; only 01-01's regime was known at its open
        assert set(t["regime"]) == {"bull"}

    def test_buckets_and_direction(self):
        opens = _panel(A=[100, 97, 98])
        closes = _panel(A=[100, 98, 97])
        no, nc = _flat_nifty()
        t = gap_trades(opens, closes, no, nc)
        assert set(t["gap_bucket"]) == {"2-4%"}
        assert set(t["gap_dir"]) == {"down"}


class TestDiagnostics:
    def test_decomposition_splits_overnight_and_intraday(self):
        opens = _panel(A=[100, 110, 110])
        closes = _panel(A=[100, 100, 110])
        d = return_decomposition(opens, closes)
        assert d.loc[2024, "overnight_pct"] == pytest.approx(
            np.log(1.1) * 100 * 2, abs=0.01
        )
        assert d.loc[2024, "intraday_pct"] == pytest.approx(
            np.log(100 / 110) * 100, abs=0.01
        )

    def test_year_consistency(self):
        t = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2022-05-01", "2023-05-01", "2024-05-01"]),
                "net_return_pct": [0.1, -0.2, 0.3],
            }
        )
        assert year_consistency(t) == pytest.approx(2 / 3)
