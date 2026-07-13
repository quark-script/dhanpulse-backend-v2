"""Tests for the edge-discovery expectancy analyzer.

Measurement correctness is the entire point of this module — a buggy analyzer
gives false confidence in a non-existent edge. Every stat is checked against a
hand-computed fixture.
"""

import numpy as np
import pandas as pd

from app.research.expectancy import (
    BootstrapConfig,
    ExpectancyStats,
    compute_expectancy,
    slice_expectancy,
)

# Fixture: 5 trades, net_return_pct in percent units.
#   winners (net>0): 1.0, 2.0, 0.5  -> 3
#   losers  (net<0): -0.5, -1.0     -> 2
#   mean = (1 - 0.5 + 2 - 1 + 0.5)/5 = 0.4
#   total = 2.0
#   avg_loss = (0.5 + 1.0)/2 = 0.75
#   expectancy_r = 0.4 / 0.75 = 0.53333...
_RETURNS = [1.0, -0.5, 2.0, -1.0, 0.5]


def _rows(returns, **extra_cols):
    data = {"net_return_pct": list(returns)}
    for k, v in extra_cols.items():
        data[k] = v
    return pd.DataFrame(data)


class TestComputeExpectancy:
    def test_returns_expectancy_stats(self):
        stats = compute_expectancy(_rows(_RETURNS))
        assert isinstance(stats, ExpectancyStats)

    def test_n_trades(self):
        assert compute_expectancy(_rows(_RETURNS)).n_trades == 5

    def test_win_rate_counts_positive_net_returns(self):
        assert compute_expectancy(_rows(_RETURNS)).win_rate == 0.6

    def test_mean_net_return_pct(self):
        assert compute_expectancy(_rows(_RETURNS)).mean_net_return_pct == 0.4

    def test_total_net_pnl_pct(self):
        assert compute_expectancy(_rows(_RETURNS)).total_net_pnl_pct == 2.0

    def test_expectancy_r_in_units_of_average_loss(self):
        stats = compute_expectancy(_rows(_RETURNS))
        assert stats.expectancy_r == 0.4 / 0.75

    def test_ci_brackets_the_mean(self):
        stats = compute_expectancy(_rows(_RETURNS))
        assert stats.ci_low < stats.mean_net_return_pct < stats.ci_high

    def test_bootstrap_ci_is_deterministic_under_seed(self):
        a = compute_expectancy(_rows(_RETURNS))
        b = compute_expectancy(_rows(_RETURNS))
        assert a.ci_low == b.ci_low
        assert a.ci_high == b.ci_high

    def test_bootstrap_bounded_memory_on_large_n(self):
        # A 500k-trade slice must not allocate an (n_resamples x n) matrix
        # (3.8 GiB at n=500k — this OOM-froze the machine twice). Cap the
        # allocation and verify the CI still comes out sane.
        import resource

        rng = np.random.default_rng(0)
        big = pd.DataFrame({"net_return_pct": rng.normal(0.0, 1.0, 500_000)})
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, hard))
        try:
            stats = compute_expectancy(big)
        finally:
            resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
        assert stats.ci_low < 0.0 < stats.ci_high

    def test_different_seed_can_shift_ci(self):
        a = compute_expectancy(
            _rows(_RETURNS), bootstrap=BootstrapConfig(seed=1)
        )
        b = compute_expectancy(
            _rows(_RETURNS), bootstrap=BootstrapConfig(seed=999)
        )
        # Not asserting a specific direction — just that the seed is wired in.
        assert (a.ci_low, a.ci_high) != (b.ci_low, b.ci_high)


class TestDegenerateInputs:
    def test_empty_rows(self):
        stats = compute_expectancy(_rows([]))
        assert stats.n_trades == 0
        assert stats.win_rate == 0.0
        assert stats.mean_net_return_pct == 0.0
        assert stats.total_net_pnl_pct == 0.0
        assert stats.expectancy_r == 0.0
        assert stats.ci_low == 0.0
        assert stats.ci_high == 0.0

    def test_all_winners_gives_infinite_expectancy_r(self):
        # No losing trade -> R (average loss) is undefined; edge is unbounded.
        stats = compute_expectancy(_rows([1.0, 2.0, 0.5]))
        assert stats.win_rate == 1.0
        assert stats.expectancy_r == float("inf")

    def test_all_flat_returns_zero_expectancy_r(self):
        stats = compute_expectancy(_rows([0.0, 0.0]))
        assert stats.win_rate == 0.0
        assert stats.expectancy_r == 0.0

    def test_single_trade_ci_is_the_point(self):
        stats = compute_expectancy(_rows([1.5]))
        assert stats.n_trades == 1
        assert stats.ci_low == 1.5
        assert stats.ci_high == 1.5


class TestSliceExpectancy:
    def test_group_by_single_dimension(self):
        rows = _rows(
            [1.0, -0.5, 2.0, -1.0],
            regime=["bull", "bull", "bear", "bear"],
        )
        result = slice_expectancy(rows, by="regime")
        assert set(result) == {"bull", "bear"}
        assert result["bull"].n_trades == 2
        assert result["bull"].mean_net_return_pct == 0.25
        assert result["bear"].mean_net_return_pct == 0.5

    def test_group_by_multiple_dimensions_keys_are_tuples(self):
        rows = _rows(
            [1.0, -0.5, 2.0],
            regime=["bull", "bull", "bear"],
            direction=["long", "short", "long"],
        )
        result = slice_expectancy(rows, by=["regime", "direction"])
        assert ("bull", "long") in result
        assert ("bull", "short") in result
        assert ("bear", "long") in result
        assert result[("bull", "long")].n_trades == 1

    def test_ml_score_quantile_buckets_from_ml_score(self):
        rows = _rows(
            [1.0, -0.5, 2.0, -1.0],
            ml_score=[0.1, 0.2, 0.8, 0.9],
        )
        result = slice_expectancy(
            rows, by="ml_score_quantile", n_quantiles=2
        )
        # Two score buckets, each holding two trades.
        assert len(result) == 2
        assert all(s.n_trades == 2 for s in result.values())

    def test_empty_input_gives_empty_dict(self):
        rows = _rows([], regime=[])
        assert slice_expectancy(rows, by="regime") == {}


class TestBootstrapConfig:
    def test_defaults(self):
        cfg = BootstrapConfig()
        assert cfg.n_resamples == 1000
        assert cfg.confidence == 0.95
        assert cfg.seed == 42

    def test_ci_width_within_data_range(self):
        # CI on the mean must sit inside the observed return range.
        returns = list(np.linspace(-2.0, 2.0, 50))
        stats = compute_expectancy(_rows(returns))
        assert min(returns) < stats.ci_low
        assert stats.ci_high < max(returns)
