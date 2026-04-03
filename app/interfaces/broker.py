"""Broker protocol — order execution interface."""

from typing import Protocol

from app.domain.enums import OrderStatus
from app.domain.portfolio import Position


class IBroker(Protocol):
    async def place_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str,
        price: float | None = None,
        trigger_price: float | None = None,
    ) -> str:
        """Place an order. Returns order ID."""
        ...

    async def cancel_order(self, order_id: str) -> bool: ...

    async def get_positions(self) -> list[Position]: ...

    async def get_order_status(self, order_id: str) -> OrderStatus: ...
