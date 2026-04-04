"""Alert ORM models — matches existing Supabase schema."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class PriceAlertModel(UUIDMixin, Base):
    __tablename__ = "price_alerts"

    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    stock_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)

    alert_type: Mapped[str] = mapped_column(String(50), nullable=False)
    target_price: Mapped[float | None] = mapped_column(Float)
    condition: Mapped[str | None] = mapped_column(String(20))
    percent_threshold: Mapped[float | None] = mapped_column(Float)
    reference_price: Mapped[float | None] = mapped_column(Float)

    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    triggered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    notification_sent: Mapped[bool] = mapped_column(Boolean, default=False)

    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AlertHistoryModel(UUIDMixin, Base):
    __tablename__ = "alert_history"

    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    alert_type: Mapped[str] = mapped_column(String(50), nullable=False)

    prediction_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    watchlist_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)

    subject: Mapped[str | None] = mapped_column(String(255))
    content: Mapped[str | None] = mapped_column(Text)

    sent_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    opened_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    clicked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    email_id: Mapped[str | None] = mapped_column(String(255))
    delivery_status: Mapped[str | None] = mapped_column(String(50))
