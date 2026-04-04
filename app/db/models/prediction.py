"""Prediction ORM model — matches existing Supabase schema."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, SmallInteger, String, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class PredictionModel(UUIDMixin, Base):
    __tablename__ = "predictions"

    stock_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, index=True)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    direction: Mapped[str] = mapped_column(String(20), nullable=False)
    conviction_score: Mapped[float] = mapped_column(Float, nullable=False)
    price_at_prediction: Mapped[float] = mapped_column(Float, nullable=False)

    # Individual indicator signals (-1, 0, +1)
    vwap_signal: Mapped[int | None] = mapped_column(SmallInteger)
    rsi_signal: Mapped[int | None] = mapped_column(SmallInteger)
    rsi_value: Mapped[float | None] = mapped_column(Float)
    ema_signal: Mapped[int | None] = mapped_column(SmallInteger)
    volume_signal: Mapped[int | None] = mapped_column(SmallInteger)
    volume_ratio: Mapped[float | None] = mapped_column(Float)
    supertrend_signal: Mapped[int | None] = mapped_column(SmallInteger)

    # Full indicator snapshot
    indicators_snapshot: Mapped[dict | None] = mapped_column(JSONB)

    # Index alignment
    nifty_direction: Mapped[str | None] = mapped_column(String(20))
    sector_direction: Mapped[str | None] = mapped_column(String(20))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # New columns (Phase 2)
    strategy_id: Mapped[str | None] = mapped_column(String(50))
    ml_score: Mapped[float | None] = mapped_column(Float)
    ml_model_version: Mapped[str | None] = mapped_column(String(50))
    entry_price: Mapped[float | None] = mapped_column(Float)
    stop_loss: Mapped[float | None] = mapped_column(Float)
    target_price: Mapped[float | None] = mapped_column(Float)
    feature_snapshot: Mapped[dict | None] = mapped_column(JSONB)
