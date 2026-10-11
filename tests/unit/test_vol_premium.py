"""Tests for the synthetic short-volatility lab."""

import math

import numpy as np
import pandas as pd
import pytest

from app.research.vol_premium import (
    OptionCostConfig,
    ShortVolConfig,
    bs_price,
    simulate_short_vol,
    summarize,
)

ZERO_COST = OptionCostConfig(
    brokerage_per_order=0,
    stt_sell_premium_pct=0,
    stt_exercise_intrinsic_pct=0,
    nse_txn_premium_pct=0,
    sebi_fee_pct=0,
    stamp_duty_buy_pct=0,
)


def _series(values, start="2024-01-01"):
    return pd.Series(
        np.asarray(values, dtype=float),
        index=pd.bdate_range(start, periods=len(values)).date,
    )


class TestBlackScholes:
    def test_put_call_parity_r0(self):
        c = bs_price(22_000, 22_100, 0.15, 7 / 365, True)
        p = bs_price(22_000, 22_100, 0.15, 7 / 365, False)
        assert c - p == pytest.approx(22_000 - 22_100, abs=1e-6)

    def test_atm_straddle_matches_rule_of_thumb(self):
        s, sig, t = 22_000.0, 0.14, 7 / 365
        straddle = bs_price(s, s, sig, t, True) + bs_price(s, s, sig, t, False)
        # ATM straddle ~= 0.8 * S * sigma * sqrt(T)
        assert straddle == pytest.approx(0.7979 * s * sig * math.sqrt(t), rel=0.01)

    def test_expired_option_is_intrinsic(self):
        assert bs_price(100, 90, 0.2, 0, True) == 10
        assert bs_price(100, 90, 0.2, 0, False) == 0


class TestShortStraddle:
    def test_flat_market_keeps_credit_minus_slippage(self):
        spot = _series([22_000] * 6)
        vix = _series([14] * 6)
        cfg = ShortVolConfig(costs=ZERO_COST, slippage_pts_per_leg=1.0)

        t = simulate_short_vol(spot, vix, cfg)

        assert len(t) == 1
        row = t.iloc[0]
        assert row["payoff_pts"] == 0
        assert row["pnl_pts"] == pytest.approx(row["credit_pts"] - 2.0)
        assert row["pnl_rs"] == pytest.approx(row["pnl_pts"] * cfg.lot_size)

    def test_entry_uses_only_entry_day_vix(self):
        # a VIX spike on expiry day must not change the premium sold
        spot = _series([22_000] * 6)
        a = simulate_short_vol(spot, _series([14] * 6), ShortVolConfig())
        b = simulate_short_vol(spot, _series([14] * 5 + [80]), ShortVolConfig())
        assert a.iloc[0]["credit_pts"] == b.iloc[0]["credit_pts"]

    def test_large_move_loses(self):
        spot = _series([22_000, 22_000, 22_000, 22_000, 22_000, 21_000])
        t = simulate_short_vol(spot, _series([14] * 6), ShortVolConfig())
        assert t.iloc[0]["payoff_pts"] == 1_000
        assert t.iloc[0]["pnl_rs"] < 0

    def test_cycles_do_not_overlap(self):
        n = 5 * 4 + 1
        t = simulate_short_vol(
            _series([22_000] * n), _series([14] * n), ShortVolConfig()
        )
        assert len(t) == 4
        assert (
            t["timestamp"].iloc[1:].to_numpy() >= t["expiry"].iloc[:-1].to_numpy()
        ).all()

    def test_costs_reduce_pnl(self):
        spot = _series([22_000] * 6)
        vix = _series([14] * 6)
        free = simulate_short_vol(spot, vix, ShortVolConfig(costs=ZERO_COST))
        paid = simulate_short_vol(spot, vix, ShortVolConfig())
        assert paid.iloc[0]["cost_rs"] > 0
        assert paid.iloc[0]["pnl_rs"] < free.iloc[0]["pnl_rs"]

    def test_realized_vol_counts_a_steady_trend(self):
        # A market falling 1% every day is not "zero vol" to an option seller:
        # realized vol is measured around zero, not around the window's mean.
        spot = _series([22_000 * 0.99**i for i in range(6)])

        row = simulate_short_vol(spot, _series([14] * 6), ShortVolConfig()).iloc[0]

        # |ln(0.99)| = 0.0100503 per day, annualized: x sqrt(252) x 100
        assert row["realized_vol"] == pytest.approx(15.954, abs=0.001)

    def test_iv_scale_below_one_shrinks_credit(self):
        spot = _series([22_000] * 6)
        vix = _series([14] * 6)
        full = simulate_short_vol(spot, vix, ShortVolConfig(iv_scale=1.0))
        haircut = simulate_short_vol(spot, vix, ShortVolConfig(iv_scale=0.9))
        assert haircut.iloc[0]["credit_pts"] < full.iloc[0]["credit_pts"]


class TestIronFly:
    def test_loss_is_capped_by_wings(self):
        spot = _series([22_000, 22_000, 22_000, 22_000, 22_000, 19_000])
        cfg = ShortVolConfig(wing_pct=2.0, costs=ZERO_COST, slippage_pts_per_leg=0)

        row = simulate_short_vol(spot, _series([14] * 6), cfg).iloc[0]

        wing = 450.0  # 2% of 22,000 = 440, rounded to the 50-pt strike grid
        assert row["payoff_pts"] == pytest.approx(wing)
        assert row["pnl_pts"] == pytest.approx(row["credit_pts"] - wing)
        assert row["margin_rs"] == pytest.approx(
            (wing - row["credit_pts"]) * cfg.lot_size
        )

    def test_exercised_long_wing_pays_stt_on_intrinsic(self):
        # Exercise STT is 0.15% of intrinsic value from 1-Apr-2026 (Budget 2026).
        spot = _series([22_000] * 5 + [19_000])
        vix = _series([14] * 6)
        no_exercise_stt = OptionCostConfig(stt_exercise_intrinsic_pct=0)

        charged = simulate_short_vol(spot, vix, ShortVolConfig(wing_pct=2.0)).iloc[0]
        free = simulate_short_vol(
            spot, vix, ShortVolConfig(wing_pct=2.0, costs=no_exercise_stt)
        ).iloc[0]

        # long 21,550 put settles 2,550 ITM; 2,550 x 65 lot x 0.15% = Rs 248.63
        assert charged["cost_rs"] - free["cost_rs"] == pytest.approx(248.625)


class TestSummary:
    def test_drawdown_and_premium_stats(self):
        trades = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-15"]),
                "pnl_rs": [100.0, -300.0, 50.0],
                "margin_rs": [1000.0, 1000.0, 1000.0],
                "vix": [15.0, 15.0, 15.0],
                "realized_vol": [10.0, 30.0, 12.0],
            }
        )
        s = summarize(trades)
        assert s.max_drawdown_rs == -300.0
        assert s.max_drawdown_x_margin == pytest.approx(-0.3)
        assert s.pct_implied_above_realized == pytest.approx(2 / 3)
        assert s.yearly_pnl_rs == {2024: -150.0}
