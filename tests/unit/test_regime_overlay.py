"""Tests for the regime-scaled index overlay (risk-adjusted core).

The core dials index exposure up/down by market regime, acting on the PRIOR
day's regime (no look-ahead). These check the mechanics — exposure, cash
yield, rebalance cost, no-look-ahead — and the summary metrics.
"""

import numpy as np
import pandas as pd
import pytest

from app.research.regime_overlay import (
    OverlayResult,
    RegimeExposure,
    annualized_sharpe,
    cagr_pct,
    max_drawdown_pct,
    simulate_regime_overlay,
)


def _frame(closes, regimes, start="2020-01-01"):
    n = len(closes)
    ts = pd.date_range(start, periods=n, freq="D", tz="Asia/Kolkata")
    return pd.DataFrame({"timestamp": ts, "close": closes, "regime": regimes})


class TestMetrics:
    def test_cagr_doubling_in_one_year(self):
        assert cagr_pct(np.array([100.0, 200.0]), years=1.0) == pytest.approx(100.0)

    def test_max_drawdown_peak_to_trough(self):
        # 100 -> 120 -> 90 -> 130: worst drop is 120->90 = 25%.
        eq = np.array([100.0, 120.0, 90.0, 130.0])
        assert max_drawdown_pct(eq) == pytest.approx(25.0)

    def test_sharpe_zero_for_flat(self):
        assert annualized_sharpe(np.zeros(50)) == 0.0

    def test_sharpe_positive_for_steady_gains(self):
        # Mostly-positive returns with small variation -> positive Sharpe.
        rng = np.random.default_rng(0)
        rets = 0.001 + rng.normal(0, 0.0002, 200)
        assert annualized_sharpe(rets) > 0


class TestExposure:
    def test_full_exposure_matches_index(self):
        # exposure 1.0 everywhere, no cost/yield -> equity tracks the index.
        closes = [100.0, 110.0, 121.0]
        r = simulate_regime_overlay(
            _frame(closes, ["bull", "bull", "bull"]),
            RegimeExposure({"bull": 1.0}),
            cash_annual_yield_pct=0.0,
            rebalance_cost_bps=0.0,
        )
        assert r.final_equity == pytest.approx(1.21, abs=1e-6)

    def test_zero_exposure_stays_in_cash(self):
        # bear everywhere, exposure 0, cash yield 0 -> flat despite index moves.
        closes = [100.0, 80.0, 60.0]
        r = simulate_regime_overlay(
            _frame(closes, ["bear", "bear", "bear"]),
            RegimeExposure({"bear": 0.0}),
            cash_annual_yield_pct=0.0,
            rebalance_cost_bps=0.0,
        )
        assert r.final_equity == pytest.approx(1.0, abs=1e-6)

    def test_cash_earns_yield(self):
        # 100% cash for ~1 year at 6% -> ~+6%.
        closes = list(np.linspace(100, 50, 253))  # index halves; we're in cash
        r = simulate_regime_overlay(
            _frame(closes, ["bear"] * 253),
            RegimeExposure({"bear": 0.0}),
            cash_annual_yield_pct=6.0,
            rebalance_cost_bps=0.0,
        )
        assert r.final_equity == pytest.approx(1.06, abs=0.005)


class TestNoLookAhead:
    def test_acts_on_prior_day_regime(self):
        # Day 2 is flagged bear but the big drop happens ON day 2. Exposure on
        # day 2 uses day 1's regime (bull=full), so we DO eat day 2's drop;
        # day 3 uses day 2's bear flag -> in cash for day 3.
        closes = [100.0, 70.0, 40.0]  # -30% on d2, -43% on d3
        regimes = ["bull", "bear", "bear"]
        r = simulate_regime_overlay(
            _frame(closes, regimes),
            RegimeExposure({"bull": 1.0, "bear": 0.0}),
            cash_annual_yield_pct=0.0,
            rebalance_cost_bps=0.0,
        )
        # d2 return eaten (prior regime bull), d3 return avoided (prior bear).
        assert r.final_equity == pytest.approx(0.70, abs=1e-6)


class TestCostAndResult:
    def test_rebalance_incurs_cost(self):
        # Exposure flips 1->0->1; each flip pays turnover cost.
        closes = [100.0, 100.0, 100.0, 100.0]
        regimes = ["bull", "bull", "bear", "bull"]  # prior-regime flips on d3,d4
        r = simulate_regime_overlay(
            _frame(closes, regimes),
            RegimeExposure({"bull": 1.0, "bear": 0.0}),
            cash_annual_yield_pct=0.0,
            rebalance_cost_bps=10.0,
        )
        assert r.final_equity < 1.0  # flat index but costs paid
        assert r.annual_turnover > 0

    def test_returns_result_type(self):
        r = simulate_regime_overlay(
            _frame([100.0, 101.0], ["bull", "bull"]),
            RegimeExposure({"bull": 1.0}),
        )
        assert isinstance(r, OverlayResult)
        assert 0.0 <= r.avg_exposure <= 1.0

    def test_unknown_regime_defaults_to_full(self):
        # A regime not in the map -> default weight 1.0 (fully invested).
        r = simulate_regime_overlay(
            _frame([100.0, 110.0], ["bull", "mystery"]),
            RegimeExposure({"bull": 1.0}),
            cash_annual_yield_pct=0.0,
            rebalance_cost_bps=0.0,
        )
        assert r.final_equity == pytest.approx(1.10, abs=1e-6)
