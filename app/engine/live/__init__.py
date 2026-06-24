"""Live execution — real-time intraday trading loop (issue #35).

Tick-driven pipeline: market data → strategy signals → ML score filter → risk
check → position sizing → paper execution → decision logging, with a thin
market-hours scheduler and a live-vs-backtest comparison report.
"""

from app.engine.live.aggregator import TickAggregator
from app.engine.live.comparison import (
    ComparisonReport,
    LiveBacktestComparison,
    SideSummary,
)
from app.engine.live.decision_log import DecisionAction, DecisionLog, DecisionRecord
from app.engine.live.loop import ExecutionLoop
from app.engine.live.scheduler import ExecutionScheduler
from app.engine.live.score_filter import (
    PassThroughScoreFilter,
    ScoreFilter,
    ScoreResult,
)

__all__ = [
    "ComparisonReport",
    "DecisionAction",
    "DecisionLog",
    "DecisionRecord",
    "ExecutionLoop",
    "ExecutionScheduler",
    "LiveBacktestComparison",
    "PassThroughScoreFilter",
    "ScoreFilter",
    "ScoreResult",
    "SideSummary",
    "TickAggregator",
]
