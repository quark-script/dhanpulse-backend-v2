"""Trade journal ORM model — matches existing Supabase schema."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, Uuid, func
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class TradeJournalModel(UUIDMixin, Base):
    __tablename__ = "trade_journal_entries"

    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)

    prediction_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    virtual_position_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    real_position_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)

    title: Mapped[str | None] = mapped_column(String(255))
    content: Mapped[str] = mapped_column(Text, nullable=False)

    entry_type: Mapped[str] = mapped_column(String(20), default="general")
    tags: Mapped[list[str] | None] = mapped_column(ARRAY(String(50)))

    confidence_level: Mapped[int | None] = mapped_column(Integer)
    emotional_state: Mapped[str | None] = mapped_column(String(20))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
