"""Prediction API schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    id: UUID
    stock_id: UUID
    direction: str
    conviction_score: float
    price_at_prediction: float
    predicted_at: datetime

    # Indicator signals
    vwap_signal: int | None = None
    rsi_signal: int | None = None
    rsi_value: float | None = None
    ema_signal: int | None = None
    volume_signal: int | None = None
    volume_ratio: float | None = None
    supertrend_signal: int | None = None

    # Index alignment
    nifty_direction: str | None = None
    sector_direction: str | None = None

    # New fields (Phase 1+)
    strategy_id: str | None = None
    ml_score: float | None = None
    entry_price: float | None = None
    stop_loss: float | None = None
    target_price: float | None = None

    created_at: datetime | None = None

    class Config:
        from_attributes = True
