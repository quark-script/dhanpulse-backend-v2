"""Tests for the monthly-rebalanced momentum portfolio.

Ranks the universe by trailing return (skipping the most recent stretch), holds
the top N equal-weight, rebalances monthly, marks to market daily. Selection on
a rebalance day only affects returns from the NEXT day (no look-ahead).
"""

import numpy as np
import pandas as pd
import pytest

from app.research.momentum_portfolio import (
    MomentumResult,
    build_membership_mask,
    explode_membership_snapshots,
    simulate_momentum_portfolio,
)


def _prices(data: dict[str, list[float]], start="2020-01-01"):
    n = len(next(iter(data.values())))
    idx = pd.date_range(start, periods=n, freq="B", tz="Asia/Kolkata")
    return pd.DataFrame(data, index=idx)


class TestSelection:
    def test_picks_strongest_by_trailing_return(self):
        # 80 business days; STRONG rises fastest, so top_n=1 should hold it.
        n = 80
        prices = _prices(
            {
                "STRONG": list(100 * 1.01 ** np.arange(n)),
                "MID": list(100 * 1.003 ** np.arange(n)),
                "WEAK": list(100 * 0.998 ** np.arange(n)),
            }
        )
        r = simulate_momentum_portfolio(
            prices, lookback=20, skip=0, top_n=1, cost_bps=0.0
        )
        # Holding the compounding winner -> final equity clearly > 1.
        assert r.final_equity > 1.2
        assert isinstance(r, MomentumResult)

    def test_avoids_the_loser(self):
        n = 80
        prices = _prices(
            {
                "UP": list(100 * 1.01 ** np.arange(n)),
                "DOWN": list(100 * 0.99 ** np.arange(n)),
            }
        )
        r = simulate_momentum_portfolio(
            prices, lookback=20, skip=0, top_n=1, cost_bps=0.0
        )
        assert r.final_equity > 1.0  # rode UP, not DOWN


class TestNoLookAhead:
    def test_selection_affects_only_next_day(self):
        # If selection used same-day returns, a one-day spike would be captured;
        # with next-day fills it is not. Flat then a single jump on the last day.
        n = 40
        flat = [100.0] * (n - 1) + [100.0]
        spike = [100.0] * (n - 1) + [200.0]  # jumps only on the final day
        prices = _prices({"FLAT": flat, "SPIKE": spike})
        r = simulate_momentum_portfolio(
            prices, lookback=10, skip=0, top_n=1, cost_bps=0.0
        )
        # The final-day jump cannot be earned: no day exists after it.
        assert r.final_equity == pytest.approx(1.0, abs=1e-9)


class TestMetricsAndCost:
    def test_emits_daily_equity_curve(self):
        n = 60
        prices = _prices({"A": list(100 * 1.005 ** np.arange(n)), "B": [100.0] * n})
        r = simulate_momentum_portfolio(
            prices, lookback=20, skip=0, top_n=1, cost_bps=0.0
        )
        assert len(r.equity_curve) == len(r.equity_dates) > 0
        assert r.equity_curve[-1] == pytest.approx(r.final_equity)

    def test_cost_drags_return(self):
        # Alternating leadership forces monthly turnover; cost must reduce equity.
        n = 90
        a = [100 * (1.02 if (i // 21) % 2 == 0 else 0.99) ** i for i in range(n)]
        b = [100 * (0.99 if (i // 21) % 2 == 0 else 1.02) ** i for i in range(n)]
        prices = _prices({"A": a, "B": b})
        free = simulate_momentum_portfolio(
            prices, lookback=15, skip=0, top_n=1, cost_bps=0.0
        )
        costed = simulate_momentum_portfolio(
            prices, lookback=15, skip=0, top_n=1, cost_bps=50.0
        )
        assert costed.final_equity < free.final_equity

    def test_empty_universe_is_flat(self):
        prices = _prices({"A": [100.0] * 5})
        r = simulate_momentum_portfolio(prices, lookback=20, skip=0, top_n=1)
        # Not enough history to ever select -> stays in cash, flat.
        assert r.final_equity == pytest.approx(1.0, abs=1e-9)


class TestPointInTimeMembership:
    """Survivorship-free selection: on each rebalance only names that were
    index members AS OF that date are eligible, even if a non-member is
    stronger. This is what removes the survivorship-bias inflation."""

    def test_membership_none_matches_full_universe(self):
        n = 80
        prices = _prices(
            {
                "UP": list(100 * 1.01 ** np.arange(n)),
                "DOWN": list(100 * 0.99 ** np.arange(n)),
            }
        )
        base = simulate_momentum_portfolio(
            prices, lookback=20, skip=0, top_n=1, cost_bps=0.0
        )
        explicit_none = simulate_momentum_portfolio(
            prices, lookback=20, skip=0, top_n=1, cost_bps=0.0, membership=None
        )
        assert explicit_none.final_equity == pytest.approx(base.final_equity)

    def test_nonmember_is_excluded_even_when_strongest(self):
        # UP is the strongest name, but membership marks ONLY DOWN as an index
        # member. A survivorship-free sim must be forced into DOWN and lose,
        # not ride UP. This is the whole point of point-in-time membership.
        n = 80
        prices = _prices(
            {
                "UP": list(100 * 1.01 ** np.arange(n)),
                "DOWN": list(100 * 0.99 ** np.arange(n)),
            }
        )
        membership = pd.DataFrame(
            {"UP": [False] * n, "DOWN": [True] * n}, index=prices.index
        )
        r = simulate_momentum_portfolio(
            prices,
            lookback=20,
            skip=0,
            top_n=1,
            cost_bps=0.0,
            membership=membership,
        )
        assert r.final_equity < 1.0  # forced to hold DOWN, not UP


class TestBuildMembershipMask:
    def test_ffills_snapshots_between_rebalances(self):
        rows = pd.DataFrame(
            {
                "effective_date": ["2020-01-01", "2020-01-01",
                                   "2020-02-01", "2020-02-01"],
                "symbol": ["A", "B", "B", "C"],
            }
        )
        dates = pd.date_range("2020-01-01", "2020-02-29", freq="B")
        mask = build_membership_mask(rows, dates, symbols=["A", "B", "C"])

        jan15 = pd.Timestamp("2020-01-15")  # Wednesday
        feb14 = pd.Timestamp("2020-02-14")  # Friday (after the Feb snapshot)
        assert bool(mask.loc[jan15, "A"]) is True
        assert bool(mask.loc[jan15, "B"]) is True
        assert bool(mask.loc[jan15, "C"]) is False
        # After the Feb reconstitution A is dropped, C added.
        assert bool(mask.loc[feb14, "A"]) is False
        assert bool(mask.loc[feb14, "B"]) is True
        assert bool(mask.loc[feb14, "C"]) is True

    def test_false_before_first_snapshot(self):
        rows = pd.DataFrame(
            {"effective_date": ["2020-01-01"], "symbol": ["A"]}
        )
        dates = pd.date_range("2019-12-01", "2020-01-31", freq="B")
        mask = build_membership_mask(rows, dates, symbols=["A"])
        assert bool(mask.loc[pd.Timestamp("2019-12-16"), "A"]) is False
        assert bool(mask.loc[pd.Timestamp("2020-01-16"), "A"]) is True

    def test_requested_symbol_never_a_member_is_all_false(self):
        rows = pd.DataFrame(
            {"effective_date": ["2020-01-01"], "symbol": ["A"]}
        )
        dates = pd.date_range("2020-01-01", "2020-01-31", freq="B")
        mask = build_membership_mask(rows, dates, symbols=["A", "NEVER"])
        assert "NEVER" in mask.columns
        assert not mask["NEVER"].any()


class TestExplodeMembershipSnapshots:
    def test_explodes_comma_joined_lists_per_date(self):
        df = pd.DataFrame(
            {
                "effective_date": ["2014-02-28", "2014-03-28"],
                "symbols": ["ACC,ADANIENT", "ACC,TRENT"],
            }
        )
        out = explode_membership_snapshots(df)
        assert len(out) == 4
        assert set(out.columns) >= {"effective_date", "symbol"}
        feb = set(out.loc[out.effective_date == pd.Timestamp("2014-02-28"),
                          "symbol"])
        assert feb == {"ACC", "ADANIENT"}

    def test_trims_whitespace_but_keeps_internal(self):
        # niftyhistory lists contain e.g. "ARE& M" (internal space) and can have
        # stray spaces after commas; trim the ends, preserve the middle.
        df = pd.DataFrame(
            {"effective_date": ["2014-02-28"], "symbols": ["ACC, ADANIENT,ARE& M"]}
        )
        out = explode_membership_snapshots(df)
        syms = set(out.symbol)
        # Canonicalized to NSE ticker form (no whitespace).
        assert syms == {"ACC", "ADANIENT", "ARE&M"}

    def test_effective_date_is_datetime(self):
        df = pd.DataFrame(
            {"effective_date": ["2014-02-28"], "symbols": ["ACC"]}
        )
        out = explode_membership_snapshots(df)
        assert pd.api.types.is_datetime64_any_dtype(out.effective_date)
