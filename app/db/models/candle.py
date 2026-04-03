"""Candle ORM model — matches existing Supabase schema + new interval column."""

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Float, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class CandleModel(UUIDMixin, Base):
    __tablename__ = "candles"
    __table_args__ = (
        # Existing constraint from migration 001
        UniqueConstraint("stock_id", "timestamp", name="candles_stock_id_timestamp_key"),
    )

    stock_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)
    provider: Mapped[str | None] = mapped_column(String(20), default="YAHOO_FINANCE")
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # New column (will be added via migration)
    interval_minutes: Mapped[int | None] = mapped_column(Integer, default=5)
