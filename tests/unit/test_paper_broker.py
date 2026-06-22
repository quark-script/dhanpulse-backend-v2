"""Tests for the PaperBroker — simulated Dhan order flow for paper trading."""

import pytest

from app.backtesting.slippage import FixedSlippage, NoSlippage
from app.domain.enums import OrderSide, OrderStatus, OrderType
from app.engine.broker.paper import InMemoryTradeSink, PaperBroker


@pytest.fixture
def broker() -> PaperBroker:
    return PaperBroker(slippage_model=NoSlippage(), starting_capital=1_000_000.0)


# ── Order placement & fills ─────────────────────────────────────────────


class TestMarketOrders:
    async def test_market_buy_fills_immediately_at_mark(self, broker):
        broker.update_price("RELIANCE", 100.0)
        order_id = await broker.place_order(
            "RELIANCE", OrderSide.BUY, 10, OrderType.MARKET
        )
        assert await broker.get_order_status(order_id) == OrderStatus.FILLED

    async def test_market_order_without_known_price_is_rejected(self, broker):
        order_id = await broker.place_order(
            "RELIANCE", OrderSide.BUY, 10, OrderType.MARKET
        )
        assert await broker.get_order_status(order_id) == OrderStatus.REJECTED

    async def test_slippage_makes_buy_fill_higher_than_mark(self):
        broker = PaperBroker(slippage_model=FixedSlippage(bps=50.0))
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 10, OrderType.MARKET)
        positions = await broker.get_positions()
        assert positions[0].entry_price > 100.0

    async def test_slippage_makes_sell_fill_lower_than_mark(self):
        broker = PaperBroker(slippage_model=FixedSlippage(bps=50.0))
        broker.update_price("RELIANCE", 100.0)
        # open a long, then read the realized trade's exit price on close
        await broker.place_order("RELIANCE", OrderSide.BUY, 10, OrderType.MARKET)
        await broker.place_order("RELIANCE", OrderSide.SELL, 10, OrderType.MARKET)
        trade = broker.closed_trades[0]
        assert trade.exit_price < 100.0


class TestLimitOrders:
    async def test_limit_buy_pending_until_price_crosses_down(self, broker):
        broker.update_price("RELIANCE", 105.0)
        order_id = await broker.place_order(
            "RELIANCE", OrderSide.BUY, 10, OrderType.LIMIT, price=100.0
        )
        assert await broker.get_order_status(order_id) == OrderStatus.PLACED
        broker.update_price("RELIANCE", 99.0)  # crosses limit
        assert await broker.get_order_status(order_id) == OrderStatus.FILLED

    async def test_limit_sell_pending_until_price_crosses_up(self, broker):
        broker.update_price("RELIANCE", 95.0)
        order_id = await broker.place_order(
            "RELIANCE", OrderSide.SELL, 10, OrderType.LIMIT, price=100.0
        )
        assert await broker.get_order_status(order_id) == OrderStatus.PLACED
        broker.update_price("RELIANCE", 101.0)
        assert await broker.get_order_status(order_id) == OrderStatus.FILLED


class TestStopOrders:
    async def test_stop_loss_sell_triggers_when_price_falls(self, broker):
        broker.update_price("RELIANCE", 100.0)
        order_id = await broker.place_order(
            "RELIANCE", OrderSide.SELL, 10, OrderType.SL_M, trigger_price=95.0
        )
        assert await broker.get_order_status(order_id) == OrderStatus.PLACED
        broker.update_price("RELIANCE", 94.0)
        assert await broker.get_order_status(order_id) == OrderStatus.FILLED


class TestCancel:
    async def test_cancel_pending_order(self, broker):
        broker.update_price("RELIANCE", 105.0)
        order_id = await broker.place_order(
            "RELIANCE", OrderSide.BUY, 10, OrderType.LIMIT, price=100.0
        )
        assert await broker.cancel_order(order_id) is True
        assert await broker.get_order_status(order_id) == OrderStatus.CANCELLED

    async def test_cancel_filled_order_returns_false(self, broker):
        broker.update_price("RELIANCE", 100.0)
        order_id = await broker.place_order(
            "RELIANCE", OrderSide.BUY, 10, OrderType.MARKET
        )
        assert await broker.cancel_order(order_id) is False

    async def test_cancel_unknown_order_returns_false(self, broker):
        assert await broker.cancel_order("nope") is False


# ── Position tracking & P&L ─────────────────────────────────────────────


class TestPositions:
    async def test_buy_opens_long_position(self, broker):
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 10, OrderType.MARKET)
        positions = await broker.get_positions()
        assert len(positions) == 1
        assert positions[0].symbol == "RELIANCE"
        assert positions[0].side == OrderSide.BUY
        assert positions[0].quantity == 10

    async def test_closing_sell_removes_position_and_records_trade(self, broker):
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 10, OrderType.MARKET)
        broker.update_price("RELIANCE", 110.0)
        await broker.place_order("RELIANCE", OrderSide.SELL, 10, OrderType.MARKET)
        assert await broker.get_positions() == []
        assert len(broker.closed_trades) == 1

    async def test_realized_pnl_on_winning_long(self, broker):
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 10, OrderType.MARKET)
        broker.update_price("RELIANCE", 110.0)
        await broker.place_order("RELIANCE", OrderSide.SELL, 10, OrderType.MARKET)
        # (110 - 100) * 10 = 100, minus Indian costs
        trade = broker.closed_trades[0]
        assert trade.pnl == pytest.approx(100.0 - _expected_cost(100.0, 10), abs=1.0)
        assert broker.realized_pnl == pytest.approx(trade.pnl)

    async def test_unrealized_pnl_tracks_mark(self, broker):
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 10, OrderType.MARKET)
        broker.update_price("RELIANCE", 105.0)
        positions = await broker.get_positions()
        assert positions[0].pnl == pytest.approx(50.0)  # (105-100)*10
        assert positions[0].current_price == 105.0

    async def test_short_position_profits_when_price_falls(self, broker):
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.SELL, 10, OrderType.MARKET)
        broker.update_price("RELIANCE", 90.0)
        positions = await broker.get_positions()
        assert positions[0].side == OrderSide.SELL
        assert positions[0].pnl == pytest.approx(100.0)  # (100-90)*10 short gain


# ── Trade sink ──────────────────────────────────────────────────────────


class TestTradeSink:
    async def test_injected_sink_receives_closed_trades_on_flush(self):
        sink = InMemoryTradeSink()
        broker = PaperBroker(slippage_model=NoSlippage(), trade_sink=sink)
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 5, OrderType.MARKET)
        broker.update_price("RELIANCE", 102.0)
        await broker.place_order("RELIANCE", OrderSide.SELL, 5, OrderType.MARKET)
        assert sink.trades == []  # buffered, not yet persisted
        await broker.flush()
        assert len(sink.trades) == 1
        assert sink.trades[0].symbol == "RELIANCE"
        assert sink.trades[0].quantity == 5

    async def test_flush_is_idempotent(self):
        sink = InMemoryTradeSink()
        broker = PaperBroker(slippage_model=NoSlippage(), trade_sink=sink)
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 5, OrderType.MARKET)
        await broker.place_order("RELIANCE", OrderSide.SELL, 5, OrderType.MARKET)
        await broker.flush()
        await broker.flush()  # nothing left to drain
        assert len(sink.trades) == 1


# ── DB-backed sink ──────────────────────────────────────────────────────


class _FakeRepo:
    """Captures create() kwargs in place of a real PaperTradeRepository."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    async def create(self, **kwargs):
        self.rows.append(kwargs)
        return kwargs


class TestDBTradeSink:
    async def test_record_maps_trade_to_row_with_run_id(self):
        from app.engine.broker.sink import DBTradeSink

        repo = _FakeRepo()
        sink = DBTradeSink(repo, run_id="run-42")
        broker = PaperBroker(slippage_model=NoSlippage(), trade_sink=sink)
        broker.update_price("RELIANCE", 100.0)
        await broker.place_order("RELIANCE", OrderSide.BUY, 10, OrderType.MARKET)
        broker.update_price("RELIANCE", 110.0)
        await broker.place_order("RELIANCE", OrderSide.SELL, 10, OrderType.MARKET)
        await broker.flush()

        assert len(repo.rows) == 1
        row = repo.rows[0]
        assert row["run_id"] == "run-42"
        assert row["symbol"] == "RELIANCE"
        assert row["side"] == OrderSide.BUY
        assert row["quantity"] == 10
        assert row["entry_price"] == 100.0
        assert row["exit_price"] == 110.0
        assert row["pnl"] is not None


def _expected_cost(price: float, qty: int) -> float:
    from app.labels.cost_model import calculate_trade_cost

    return calculate_trade_cost(price, qty).total
