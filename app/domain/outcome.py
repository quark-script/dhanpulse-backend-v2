"""Outcome and prediction result domain models."""

from datetime import datetime

from pydantic import BaseModel

from app.domain.enums import ActualDirection, OutcomeResult


class Outcome(BaseModel):
    """Legacy single-horizon outcome."""

    id: str | None = None
    prediction_id: str
    actual_direction: ActualDirection
    result: OutcomeResult
    price_at_prediction: float
    price_at_check: float
    price_change_pct: float
    checked_after_minutes: int
    checked_at: datetime | None = None


class PredictionOutcome(BaseModel):
    """Multi-horizon, cost-adjusted outcome with MFE/MAE."""

    id: str | None = None
    prediction_id: str
    horizon_minutes: int

    # Raw returns
    return_pct: float
    actual_direction: ActualDirection

    # Cost-adjusted returns
    net_return_pct: float
    round_trip_cost_pct: float

    # Path-dependent metrics
    mfe_pct: float  # Max Favorable Excursion
    mae_pct: float  # Max Adverse Excursion
    time_to_mfe_minutes: int | None = None

    # Target/stop analysis
    hit_target_1r: bool = False
    hit_target_1_5r: bool = False
    hit_target_2r: bool = False

    checked_at: datetime | None = None
