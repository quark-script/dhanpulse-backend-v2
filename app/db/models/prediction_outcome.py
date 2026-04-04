"""Multi-horizon prediction outcome ORM model."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, UUIDMixin


class PredictionOutcomeModel(UUIDMixin, Base):
    __tablename__ = "prediction_outcomes"

    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, nullable=False, index=True
    )
    horizon_minutes: Mapped[int] = mapped_column(Integer, nullable=False)

    # Raw returns
    return_pct: Mapped[float] = mapped_column(Float, nullable=False)
    actual_direction: Mapped[str] = mapped_column(nullable=False)

    # Cost-adjusted returns
    net_return_pct: Mapped[float] = mapped_column(Float, nullable=False)
    round_trip_cost_pct: Mapped[float] = mapped_column(Float, nullable=False)

    # Path-dependent metrics
    mfe_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    mae_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    time_to_mfe_minutes: Mapped[int | None] = mapped_column(Integer)

    # Target/stop analysis
    hit_target_1r: Mapped[bool] = mapped_column(Boolean, default=False)
    hit_target_1_5r: Mapped[bool] = mapped_column(Boolean, default=False)
    hit_target_2r: Mapped[bool] = mapped_column(Boolean, default=False)

    checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
