"""User domain models."""

from datetime import datetime

from pydantic import BaseModel


class UserProfile(BaseModel):
    id: str
    email: str | None = None
    display_name: str | None = None
    risk_tolerance: str = "moderate"
    preferred_sectors: list[str] = []
    min_conviction: float = 0.0
    created_at: datetime | None = None


class UserPreferences(BaseModel):
    min_conviction_filter: float = 0.0
    preferred_directions: list[str] = []
    preferred_strategies: list[str] = []
    notification_enabled: bool = True
