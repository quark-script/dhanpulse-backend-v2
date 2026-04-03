"""Watchlist ORM models — matches existing Supabase schema."""

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class WatchlistModel(UUIDMixin, Base):
    __tablename__ = "watchlists"

    user_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    is_public: Mapped[bool] = mapped_column(Boolean, default=False)
    public_share_token: Mapped[str | None] = mapped_column(String(255), unique=True)

    # Alert settings (from migration 003)
    alert_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    alert_min_conviction: Mapped[float] = mapped_column(Float, default=5.0)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class WatchlistItemModel(UUIDMixin, Base):
    __tablename__ = "watchlist_items"

    watchlist_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    stock_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    notes: Mapped[str | None] = mapped_column(Text)
    position: Mapped[int] = mapped_column(Integer, default=0)
    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
