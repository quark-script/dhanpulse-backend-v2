"""Daily analytics ORM model — matches existing Supabase schema."""

import uuid
from datetime import date, datetime

from sqlalchemy import Date, DateTime, Float, Integer, UniqueConstraint, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class DailyAnalyticsModel(UUIDMixin, Base):
    __tablename__ = "daily_analytics"
    __table_args__ = (
        UniqueConstraint("date", "stock_id", name="daily_analytics_date_stock_id_key"),
    )

    date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    stock_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)

    total_predictions: Mapped[int] = mapped_column(Integer, default=0)
    total_signals: Mapped[int] = mapped_column(Integer, default=0)
    correct_predictions: Mapped[int] = mapped_column(Integer, default=0)
    accuracy_pct: Mapped[float | None] = mapped_column(Float)

    vwap_accuracy: Mapped[float | None] = mapped_column(Float)
    rsi_accuracy: Mapped[float | None] = mapped_column(Float)
    ema_accuracy: Mapped[float | None] = mapped_column(Float)
    volume_accuracy: Mapped[float | None] = mapped_column(Float)
    supertrend_accuracy: Mapped[float | None] = mapped_column(Float)

    avg_conviction_score: Mapped[float | None] = mapped_column(Float)
    high_conviction_accuracy: Mapped[float | None] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
