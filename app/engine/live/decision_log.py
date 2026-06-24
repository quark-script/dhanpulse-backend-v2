"""Decision logging — a structured trail of every live trading decision.

Each signal that reaches the loop produces exactly one ``DecisionRecord``
capturing what happened and why: entered, blocked by risk, blocked by the score
filter, skipped for zero size, rejected by the broker, or an exit. The log
backs live monitoring and feeds the live-vs-backtest comparison report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import pandas as pd
import structlog

if TYPE_CHECKING:
    from datetime import datetime

    from app.domain.enums import DirectionType

logger = structlog.get_logger(__name__)


class DecisionAction(StrEnum):
    ENTERED = "entered"
    BLOCKED_RISK = "blocked_risk"
    BLOCKED_SCORE = "blocked_score"
    NO_SIZE = "no_size"
    REJECTED = "rejected"
    EXIT = "exit"


@dataclass
class DecisionRecord:
    timestamp: datetime
    symbol: str
    strategy_id: str
    direction: DirectionType
    entry_price: float
    action: DecisionAction
    reason: str = ""
    ml_score: float | None = None
    quantity: int = 0
    order_id: str | None = None
    pnl: float | None = None


@dataclass
class DecisionLog:
    """In-memory, append-only log of decisions with a DataFrame view."""

    records: list[DecisionRecord] = field(default_factory=list)

    def record(self, record: DecisionRecord) -> None:
        self.records.append(record)
        logger.info(
            "live_decision",
            symbol=record.symbol,
            strategy_id=record.strategy_id,
            direction=record.direction,
            action=record.action,
            reason=record.reason,
            quantity=record.quantity,
            ml_score=record.ml_score,
            pnl=record.pnl,
        )

    def to_dataframe(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame()
        return pd.DataFrame([asdict(r) for r in self.records])
