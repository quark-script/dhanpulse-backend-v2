"""Risk management domain models."""

from pydantic import BaseModel


class RiskCheck(BaseModel):
    """Result of a pre-trade risk check."""

    passed: bool
    reason: str | None = None
    max_position_size: int | None = None


class RiskLimits(BaseModel):
    max_positions: int = 5
    max_sector_exposure_pct: float = 40.0
    max_daily_loss_pct: float = 2.0
    max_consecutive_losses: int = 5
    max_single_trade_risk_pct: float = 1.0
    max_drawdown_pct: float = 5.0  # peak-to-trough equity drawdown circuit breaker
    high_vix_threshold: float = 30.0  # India VIX kill-switch level


class CircuitBreaker(BaseModel):
    triggered: bool = False
    reason: str | None = None
    cooldown_minutes: int = 0
