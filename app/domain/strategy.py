"""Strategy domain models — configuration and results."""

from datetime import time

from pydantic import BaseModel, Field

from app.domain.enums import DirectionType, Interval, StrategyId
from app.domain.prediction import Signal


class StrategyConfig(BaseModel):
    """Configuration for a trading strategy."""

    strategy_id: StrategyId
    display_name: str
    description: str = ""
    version: str = "1.0.0"

    # Timeframe
    interval: Interval = Interval.MIN_5
    warmup_candles: int = Field(default=30, ge=1, description="Candles needed before signals")

    # Market hours (IST)
    earliest_entry: time = time(9, 30)  # skip opening noise
    latest_entry: time = time(15, 0)  # stop entering before close
    force_exit_time: time = time(15, 15)  # square off deadline

    # Risk defaults
    default_stop_pct: float = Field(default=0.5, ge=0.0, description="Default stop loss %")
    default_target_pct: float = Field(default=1.0, ge=0.0, description="Default target %")
    max_signals_per_run: int = Field(default=10, ge=1)

    # Allowed directions
    allowed_directions: list[DirectionType] = Field(
        default=[DirectionType.LONG, DirectionType.SHORT],
    )

    # Strategy-specific parameters
    parameters: dict[str, float | int | str | bool] = Field(default_factory=dict)


class StrategyResult(BaseModel):
    """Result of running a strategy on a set of stocks."""

    strategy_id: StrategyId
    signals: list[Signal]
    stocks_analyzed: int
    signals_generated: int
    metadata: dict[str, float | int | str] = Field(default_factory=dict)
