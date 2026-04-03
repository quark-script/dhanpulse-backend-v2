"""Portfolio and position domain models."""

from datetime import datetime

from pydantic import BaseModel

from app.domain.enums import OrderSide


class Position(BaseModel):
    id: str | None = None
    stock_id: str
    symbol: str
    side: OrderSide
    quantity: int
    entry_price: float
    current_price: float | None = None
    stop_loss: float | None = None
    target_price: float | None = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    opened_at: datetime | None = None


class Trade(BaseModel):
    id: str | None = None
    stock_id: str
    symbol: str
    side: OrderSide
    quantity: int
    entry_price: float
    exit_price: float | None = None
    pnl: float | None = None
    pnl_pct: float | None = None
    strategy_id: str | None = None
    opened_at: datetime | None = None
    closed_at: datetime | None = None


class Portfolio(BaseModel):
    positions: list[Position] = []
    total_capital: float = 0.0
    used_capital: float = 0.0
    available_capital: float = 0.0
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
