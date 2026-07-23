"""Tests for the delivery (CNC) cost model.

Hand-computed fixture: price 500, qty 100 -> single-leg turnover 50,000.
  Brokerage: 0 (Dhan delivery is free)
  STT: 0.1% x 2 sides            = 100.00
  NSE txn: 0.00297% x 2 sides    =   2.97
  SEBI: 0.0001% x 2 sides        =   0.10
  Stamp: 0.015% buy only         =   7.50
  DP charge (per sell)           =  15.34
  GST: 18% x (nse + dp)          =   3.2958
  total                          = 129.2058  -> 0.2584% of 50,000
"""

import pytest

from app.labels.cost_model import (
    calculate_delivery_cost,
    delivery_net_return_pct,
)


class TestCalculateDeliveryCost:
    def test_zero_brokerage(self):
        assert calculate_delivery_cost(500.0, 100).brokerage == 0.0

    def test_stt_both_sides(self):
        assert calculate_delivery_cost(500.0, 100).stt == pytest.approx(100.0)

    def test_nse_charges(self):
        assert calculate_delivery_cost(500.0, 100).nse_charges == pytest.approx(2.97)

    def test_sebi_fee(self):
        assert calculate_delivery_cost(500.0, 100).sebi_fee == pytest.approx(0.10)

    def test_stamp_duty_buy_only(self):
        assert calculate_delivery_cost(500.0, 100).stamp_duty == pytest.approx(7.50)

    def test_dp_charge_flat(self):
        assert calculate_delivery_cost(500.0, 100).dp_charge == pytest.approx(15.34)

    def test_gst_on_charges_and_dp(self):
        assert calculate_delivery_cost(500.0, 100).gst == pytest.approx(3.30, abs=0.01)

    def test_total_and_pct(self):
        b = calculate_delivery_cost(500.0, 100)
        assert b.total == pytest.approx(129.21, abs=0.01)
        assert b.total_pct == pytest.approx(0.2584, abs=0.0002)

    def test_dp_charge_dominates_small_trades(self):
        # Rs 5,000 position: flat DP makes pct cost much worse.
        small = calculate_delivery_cost(50.0, 100)
        big = calculate_delivery_cost(500.0, 100)
        assert small.total_pct > big.total_pct

    def test_zero_turnover_no_division_error(self):
        assert calculate_delivery_cost(0.0, 0).total_pct == 0.0


class TestDeliveryNetReturn:
    def test_subtracts_round_trip_cost(self):
        net = delivery_net_return_pct(1.0, 500.0, 100)
        assert net == pytest.approx(1.0 - 0.2584, abs=0.001)
