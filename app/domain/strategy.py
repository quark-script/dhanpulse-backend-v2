"""Strategy result domain models."""

from pydantic import BaseModel

from app.domain.enums import StrategyId
from app.domain.prediction import Signal


class StrategyResult(BaseModel):
    """Result of running a strategy on a set of stocks."""

    strategy_id: StrategyId
    signals: list[Signal]
    stocks_analyzed: int
    signals_generated: int
