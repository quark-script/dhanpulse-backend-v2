"""User profile ORM model — matches existing Supabase schema."""

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base


class UserProfileModel(Base):
    __tablename__ = "user_profiles"

    id: Mapped[str] = mapped_column(String, primary_key=True)  # matches auth.users.id

    # Personal information
    email: Mapped[str | None] = mapped_column(String(255))
    full_name: Mapped[str | None] = mapped_column(String(255))
    phone: Mapped[str | None] = mapped_column(String(20))

    # Trading preferences
    experience_level: Mapped[str] = mapped_column(String(20), default="beginner")
    risk_tolerance: Mapped[str] = mapped_column(String(20), default="moderate")
    capital_per_trade: Mapped[float] = mapped_column(Float, default=10000.00)
    max_loss_pct: Mapped[float] = mapped_column(Float, default=2.00)

    # Account status
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # Admin (from migration 005)
    role: Mapped[str] = mapped_column(String(20), default="user", nullable=False)
    invited_by: Mapped[str | None] = mapped_column(String)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
