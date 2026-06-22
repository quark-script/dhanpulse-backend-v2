"""Paper trading broker — simulates Dhan order flow in memory.

Implements the IBroker protocol so the live execution engine can run against a
simulated venue identical in shape to the real Dhan adapter. Orders fill against
the latest marked price per symbol (fed via ``update_price``), adjusted by a
pluggable slippage model. Positions net per symbol (one long or short at a time,
no averaging across sides); when a position closes, a completed Trade is buffered
and later drained to an injected TradeSink for persistence.

Driving model (used by the Phase 8 real-time loop, #35):
  - ``update_price(symbol, price)`` on every tick → marks the book and triggers
    any resting LIMIT/SL orders whose condition is now met (synchronous).
  - ``place_order(...)`` queues or immediately fills depending on order type.
  - ``await flush()`` persists buffered closed trades through the TradeSink.

Fill bookkeeping is synchronous and I/O-free; the only async boundary is
``flush``, which keeps the broker fully unit-testable. The DB-backed sink lives
in ``sink.py``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

import structlog

from app.backtesting.slippage import NoSlippage, SlippageModel
from app.domain.enums import DirectionType, OrderSide, OrderStatus, OrderType
from app.domain.execution import Order
from app.domain.portfolio import Position, Trade
from app.labels.cost_model import calculate_trade_cost

logger = structlog.get_logger(__name__)


class TradeSink(Protocol):
    """Receives completed (closed) paper trades for persistence."""

    async def record(self, trade: Trade) -> None: ...


class InMemoryTradeSink:
    """Default sink — keeps closed trades in a list. Used in tests and dry runs."""

    def __init__(self) -> None:
        self.trades: list[Trade] = []

    async def record(self, trade: Trade) -> None:
        self.trades.append(trade)


@dataclass
class _OpenPosition:
    """Internal per-symbol position state."""

    symbol: str
    side: OrderSide
    quantity: int
    avg_entry_price: float
    opened_at: datetime
    mark_price: float = field(default=0.0)

    def unrealized_pnl(self, mark: float) -> float:
        if self.side == OrderSide.BUY:
            return (mark - self.avg_entry_price) * self.quantity
        return (self.avg_entry_price - mark) * self.quantity


class PaperBroker:
    """In-memory simulated broker implementing the IBroker protocol."""

    def __init__(
        self,
        slippage_model: SlippageModel | None = None,
        starting_capital: float = 1_000_000.0,
        trade_sink: TradeSink | None = None,
    ) -> None:
        self._slippage = slippage_model or NoSlippage()
        self._starting_capital = starting_capital
        self.trade_sink: TradeSink = trade_sink or InMemoryTradeSink()

        self._orders: dict[str, Order] = {}
        self._pending: list[str] = []  # order ids awaiting trigger
        self._positions: dict[str, _OpenPosition] = {}
        self._marks: dict[str, float] = {}
        self._closed_trades: list[Trade] = []
        self._unflushed: list[Trade] = []
        self.realized_pnl: float = 0.0

        self._log = logger.bind(component="paper_broker")

    # ── IBroker protocol ─────────────────────────────────────────────────

    async def place_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str,
        price: float | None = None,
        trigger_price: float | None = None,
    ) -> str:
        order = Order(
            order_id=str(uuid.uuid4()),
            symbol=symbol,
            side=OrderSide(side),
            quantity=quantity,
            order_type=OrderType(order_type),
            price=price,
            trigger_price=trigger_price,
            status=OrderStatus.PENDING,
        )
        self._orders[order.order_id] = order

        if order.order_type == OrderType.MARKET:
            mark = self._marks.get(symbol)
            if mark is None:
                order.status = OrderStatus.REJECTED
                order.reject_reason = "no market price available"
                self._log.warning(
                    "order_rejected", symbol=symbol, reason=order.reject_reason
                )
            else:
                self._fill(order, mark)
        else:
            order.status = OrderStatus.PLACED
            self._pending.append(order.order_id)

        return order.order_id

    async def cancel_order(self, order_id: str) -> bool:
        order = self._orders.get(order_id)
        if order is None or order.status != OrderStatus.PLACED:
            return False
        order.status = OrderStatus.CANCELLED
        if order_id in self._pending:
            self._pending.remove(order_id)
        return True

    async def get_positions(self) -> list[Position]:
        result: list[Position] = []
        for pos in self._positions.values():
            mark = self._marks.get(pos.symbol, pos.avg_entry_price)
            pnl = pos.unrealized_pnl(mark)
            cost_basis = pos.avg_entry_price * pos.quantity
            result.append(
                Position(
                    stock_id="",
                    symbol=pos.symbol,
                    side=pos.side,
                    quantity=pos.quantity,
                    entry_price=pos.avg_entry_price,
                    current_price=mark,
                    pnl=pnl,
                    pnl_pct=(pnl / cost_basis * 100) if cost_basis > 0 else 0.0,
                    opened_at=pos.opened_at,
                )
            )
        return result

    async def get_order_status(self, order_id: str) -> OrderStatus:
        order = self._orders.get(order_id)
        return order.status if order is not None else OrderStatus.REJECTED

    # ── Paper-specific: market data feed & persistence ───────────────────

    def update_price(self, symbol: str, price: float) -> None:
        """Mark a symbol to a new price and fill any resting orders it triggers."""
        self._marks[symbol] = price
        if symbol in self._positions:
            self._positions[symbol].mark_price = price
        for order_id in list(self._pending):  # snapshot — _fill mutates _pending
            order = self._orders[order_id]
            if order.symbol == symbol and self._should_trigger(order, price):
                self._pending.remove(order_id)
                self._fill(order, price)

    async def flush(self) -> None:
        """Persist buffered closed trades through the injected TradeSink."""
        while self._unflushed:
            await self.trade_sink.record(self._unflushed.pop(0))

    @property
    def closed_trades(self) -> list[Trade]:
        return list(self._closed_trades)

    # ── Fill mechanics (synchronous) ─────────────────────────────────────

    def _should_trigger(self, order: Order, price: float) -> bool:
        if order.status != OrderStatus.PLACED:
            return False
        if order.order_type == OrderType.LIMIT:
            assert order.price is not None
            if order.side == OrderSide.BUY:
                return price <= order.price
            return price >= order.price
        if order.order_type in (OrderType.SL, OrderType.SL_M):
            assert order.trigger_price is not None
            # Stop sell triggers on a fall through the level; stop buy on a rise.
            if order.side == OrderSide.SELL:
                return price <= order.trigger_price
            return price >= order.trigger_price
        return False

    def _fill(self, order: Order, mark: float) -> None:
        fill_price = self._slippage.apply(
            mark,
            DirectionType.LONG,
            is_entry=(order.side == OrderSide.BUY),
            quantity=order.quantity,
        )
        order.status = OrderStatus.FILLED
        order.filled_price = fill_price
        order.filled_at = datetime.now()
        self._apply_fill(order.symbol, order.side, order.quantity, fill_price)
        self._log.info(
            "order_filled",
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            fill_price=round(fill_price, 2),
        )

    def _apply_fill(
        self, symbol: str, side: OrderSide, quantity: int, fill_price: float
    ) -> None:
        existing = self._positions.get(symbol)

        # Opening a fresh position.
        if existing is None:
            self._positions[symbol] = _OpenPosition(
                symbol=symbol,
                side=side,
                quantity=quantity,
                avg_entry_price=fill_price,
                opened_at=datetime.now(),
                mark_price=fill_price,
            )
            return

        # Same-side fill → average in.
        if existing.side == side:
            total = existing.quantity + quantity
            existing.avg_entry_price = (
                existing.avg_entry_price * existing.quantity + fill_price * quantity
            ) / total
            existing.quantity = total
            return

        # Opposite side → reduce/close.
        closed_qty = min(existing.quantity, quantity)
        self._close_quantity(existing, closed_qty, fill_price)

        if quantity > existing.quantity:
            # Closed the whole position; open the remainder on the new side.
            remainder = quantity - existing.quantity
            del self._positions[symbol]
            self._positions[symbol] = _OpenPosition(
                symbol=symbol,
                side=side,
                quantity=remainder,
                avg_entry_price=fill_price,
                opened_at=datetime.now(),
                mark_price=fill_price,
            )
        else:
            existing.quantity -= closed_qty
            if existing.quantity == 0:
                del self._positions[symbol]

    def _close_quantity(
        self, pos: _OpenPosition, quantity: int, exit_price: float
    ) -> None:
        if pos.side == OrderSide.BUY:
            gross = (exit_price - pos.avg_entry_price) * quantity
        else:
            gross = (pos.avg_entry_price - exit_price) * quantity

        cost = calculate_trade_cost(pos.avg_entry_price, quantity).total
        net = gross - cost
        self.realized_pnl += net

        cost_basis = pos.avg_entry_price * quantity
        trade = Trade(
            stock_id="",
            symbol=pos.symbol,
            side=pos.side,
            quantity=quantity,
            entry_price=pos.avg_entry_price,
            exit_price=exit_price,
            pnl=net,
            pnl_pct=(net / cost_basis * 100) if cost_basis > 0 else 0.0,
            opened_at=pos.opened_at,
            closed_at=datetime.now(),
        )
        self._closed_trades.append(trade)
        self._unflushed.append(trade)
