"""Outcome API schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class PredictionOutcomeResponse(BaseModel):
    id: UUID
    prediction_id: UUID
    horizon_minutes: int
    return_pct: float
    net_return_pct: float
    round_trip_cost_pct: float
    actual_direction: str
    mfe_pct: float
    mae_pct: float
    time_to_mfe_minutes: int | None = None
    hit_target_1r: bool
    hit_target_1_5r: bool
    hit_target_2r: bool
    checked_at: datetime

    class Config:
        from_attributes = True


class TrackOutcomesResponse(BaseModel):
    predictions_checked: int
    outcomes_created: int
