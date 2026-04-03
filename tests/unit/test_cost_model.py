"""Tests for the Indian market cost model."""

from app.domain.cost import CostModelConfig
from app.labels.cost_model import calculate_trade_cost, net_return_pct


class TestCalculateTradeCost:
    def test_typical_nifty50_trade(self):
        """100 shares @ Rs 2500 — typical NIFTY 50 stock."""
        cost = calculate_trade_cost(price=2500, quantity=100)
        # Total should be ~0.05-0.08% of turnover
        assert 0.04 < cost.total_pct < 0.10
        assert cost.total > 0
        assert cost.brokerage == 40.0  # Rs 20 * 2 legs

    def test_small_trade_uses_flat_brokerage(self):
        """For small trades, flat Rs 20/leg is cheaper than 0.03% cap."""
        cost = calculate_trade_cost(price=500, quantity=10)
        # Turnover = 5000, 0.03% of 5000 = 1.5, but flat = 20
        # So brokerage should be min(20, 1.5) * 2 = 3.0
        assert cost.brokerage == 3.0

    def test_large_trade_uses_pct_cap(self):
        """For large trades, 0.03% cap is cheaper than Rs 20 flat."""
        cost = calculate_trade_cost(price=5000, quantity=500)
        # Turnover = 2,500,000; 0.03% = 750 per leg, flat = 20
        # min(20, 750) * 2 = 40
        assert cost.brokerage == 40.0

    def test_stt_only_on_sell(self):
        """STT is 0.025% on sell turnover only (one leg)."""
        cost = calculate_trade_cost(price=1000, quantity=100)
        expected_stt = 1000 * 100 * 0.025 / 100
        assert cost.stt == round(expected_stt, 2)

    def test_gst_on_brokerage_plus_nse(self):
        """GST is 18% on (brokerage + NSE transaction charges)."""
        cost = calculate_trade_cost(price=2000, quantity=100)
        expected_gst = (cost.brokerage + cost.nse_charges) * 18 / 100
        assert cost.gst == round(expected_gst, 2)

    def test_zero_quantity(self):
        """Zero quantity should give zero costs."""
        cost = calculate_trade_cost(price=1000, quantity=0)
        assert cost.total == 0.0
        assert cost.total_pct == 0.0

    def test_custom_config(self):
        """Custom cost model parameters override defaults."""
        config = CostModelConfig(
            brokerage_per_order=0,  # zero brokerage broker
            stt_sell_pct=0.025,
            stamp_duty_pct=0.005,  # Maharashtra higher stamp duty
        )
        cost = calculate_trade_cost(price=2000, quantity=100, config=config)
        assert cost.brokerage == 0.0
        assert cost.stamp_duty == round(2000 * 100 * 0.005 / 100, 2)

    def test_all_components_positive(self):
        """Every cost component should be non-negative."""
        cost = calculate_trade_cost(price=3000, quantity=50)
        assert cost.brokerage >= 0
        assert cost.stt >= 0
        assert cost.nse_charges >= 0
        assert cost.sebi_fee >= 0
        assert cost.stamp_duty >= 0
        assert cost.gst >= 0
        assert cost.total >= 0

    def test_total_is_sum_of_components(self):
        """Total should equal sum of all components."""
        cost = calculate_trade_cost(price=1500, quantity=200)
        expected = (
            cost.brokerage
            + cost.stt
            + cost.nse_charges
            + cost.sebi_fee
            + cost.stamp_duty
            + cost.gst
        )
        assert abs(cost.total - expected) < 0.02  # rounding tolerance


class TestNetReturnPct:
    def test_profitable_trade(self):
        """Net return = gross return - cost."""
        net = net_return_pct(
            gross_return_pct=0.50, price=2000, quantity=100
        )
        cost = calculate_trade_cost(2000, 100)
        assert abs(net - (0.50 - cost.total_pct)) < 0.001

    def test_marginal_trade_becomes_loss(self):
        """A small gross profit can become a net loss after costs."""
        net = net_return_pct(
            gross_return_pct=0.03, price=2000, quantity=100
        )
        # Costs are ~0.05%, so 0.03% gross should be negative net
        assert net < 0

    def test_losing_trade_gets_worse(self):
        """Costs make a losing trade even worse."""
        net = net_return_pct(
            gross_return_pct=-0.20, price=2000, quantity=100
        )
        assert net < -0.20
