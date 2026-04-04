"""Outcome ORM model — matches existing Supabase schema."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class OutcomeModel(UUIDMixin, Base):
    __tablename__ = "outcomes"

    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, nullable=False, unique=True, index=True
    )
    price_after_5min: Mapped[float | None] = mapped_column(Float)
    price_change_pct: Mapped[float | None] = mapped_column(Float)
    actual_direction: Mapped[str | None] = mapped_column()
    was_correct: Mapped[bool | None] = mapped_column(Boolean)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
