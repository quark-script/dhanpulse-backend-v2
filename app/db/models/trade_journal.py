"""Trade journal ORM model — matches existing Supabase schema."""

from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class TradeJournalModel(UUIDMixin, Base):
    __tablename__ = "trade_journal_entries"

    user_id: Mapped[str] = mapped_column(String, nullable=False, index=True)

    # Linked entities
    prediction_id: Mapped[str | None] = mapped_column(String)
    virtual_position_id: Mapped[str | None] = mapped_column(String)
    real_position_id: Mapped[str | None] = mapped_column(String)

    # Entry details
    title: Mapped[str | None] = mapped_column(String(255))
    content: Mapped[str] = mapped_column(Text, nullable=False)

    # Categorization
    entry_type: Mapped[str] = mapped_column(String(20), default="general")
    tags: Mapped[list[str] | None] = mapped_column(ARRAY(String(50)))

    # Emotional state
    confidence_level: Mapped[int | None] = mapped_column(Integer)
    emotional_state: Mapped[str | None] = mapped_column(String(20))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
