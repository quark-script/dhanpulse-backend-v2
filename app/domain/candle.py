"""Candle and market data domain models."""

from datetime import datetime

from pydantic import BaseModel


class Candle(BaseModel):
    id: str | None = None
    stock_id: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    interval_minutes: int = 5


class OHLCVData(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


class MarketDataResponse(BaseModel):
    symbol: str
    security_id: str | None = None
    interval: str
    candles: list[OHLCVData]
