"""Portfolio ORM models — matches existing Supabase schema."""

from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class VirtualPortfolioModel(UUIDMixin, Base):
    """Paper trading portfolio from migration 004."""

    __tablename__ = "virtual_portfolios"

    user_id: Mapped[str] = mapped_column(String, nullable=False, unique=True, index=True)

    initial_balance: Mapped[float] = mapped_column(Float, default=100000.00)
    current_balance: Mapped[float] = mapped_column(Float, default=100000.00)
    invested_amount: Mapped[float] = mapped_column(Float, default=0.00)
    total_pnl: Mapped[float] = mapped_column(Float, default=0.00)

    total_trades: Mapped[int] = mapped_column(Integer, default=0)
    winning_trades: Mapped[int] = mapped_column(Integer, default=0)
    losing_trades: Mapped[int] = mapped_column(Integer, default=0)
    avg_profit_per_trade: Mapped[float] = mapped_column(Float, default=0.00)
    avg_loss_per_trade: Mapped[float] = mapped_column(Float, default=0.00)
    largest_win: Mapped[float] = mapped_column(Float, default=0.00)
    largest_loss: Mapped[float] = mapped_column(Float, default=0.00)
    win_rate: Mapped[float] = mapped_column(Float, default=0.00)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class VirtualPositionModel(UUIDMixin, Base):
    """Paper trading positions from migration 004."""

    __tablename__ = "virtual_positions"

    user_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    prediction_id: Mapped[str | None] = mapped_column(String)
    stock_id: Mapped[str] = mapped_column(String, nullable=False, index=True)

    direction: Mapped[str] = mapped_column(String(10), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    entry_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    exit_price: Mapped[float | None] = mapped_column(Float)
    exit_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    realized_pnl: Mapped[float | None] = mapped_column(Float)
    unrealized_pnl: Mapped[float | None] = mapped_column(Float)
    pnl_percentage: Mapped[float | None] = mapped_column(Float)

    status: Mapped[str] = mapped_column(String(20), default="open")
    notes: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class RealPositionModel(UUIDMixin, Base):
    """Real trading positions from migration 004 + 006."""

    __tablename__ = "real_positions"

    user_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    prediction_id: Mapped[str | None] = mapped_column(String)
    stock_id: Mapped[str] = mapped_column(String, nullable=False, index=True)

    direction: Mapped[str] = mapped_column(String(10), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    entry_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # Targets and stops (target_price/stop_loss_price from 004, stop_loss/target_price from 006)
    target_price: Mapped[float | None] = mapped_column(Float)
    stop_loss_price: Mapped[float | None] = mapped_column(Float)
    stop_loss: Mapped[float | None] = mapped_column(Float)

    exit_price: Mapped[float | None] = mapped_column(Float)
    exit_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    exit_reason: Mapped[str | None] = mapped_column(String(20))

    realized_pnl: Mapped[float | None] = mapped_column(Float)
    unrealized_pnl: Mapped[float | None] = mapped_column(Float)
    pnl_percentage: Mapped[float | None] = mapped_column(Float)

    brokerage_charges: Mapped[float] = mapped_column(Float, default=0.00)
    taxes: Mapped[float] = mapped_column(Float, default=0.00)
    net_pnl: Mapped[float | None] = mapped_column(Float)

    status: Mapped[str] = mapped_column(String(20), default="open")
    broker: Mapped[str | None] = mapped_column(String(50))
    order_id: Mapped[str | None] = mapped_column(String(255))
    notes: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
