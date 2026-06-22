"""Execution-layer domain models — orders and fills.

Pure data, no logic. The paper/live brokers carry these through their order
lifecycle; the engine and persistence layers read them.
"""

from datetime import datetime

from pydantic import BaseModel

from app.domain.enums import OrderSide, OrderStatus, OrderType


class Order(BaseModel):
    """An order tracked through its lifecycle by a broker."""

    order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    order_type: OrderType
    price: float | None = None
    trigger_price: float | None = None
    status: OrderStatus = OrderStatus.PENDING
    filled_price: float | None = None
    filled_at: datetime | None = None
    reject_reason: str | None = None
