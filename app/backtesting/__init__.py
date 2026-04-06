"""Backtesting package."""

from app.backtesting.comparison import ComparisonResult, StrategyComparator, build_default_catalog
from app.backtesting.engine import BacktestEngine, BacktestMetrics, BacktestTrade, compute_metrics
from app.backtesting.walk_forward import WalkForwardBacktester, WalkForwardResult

__all__ = [
    "BacktestEngine",
    "BacktestMetrics",
    "BacktestTrade",
    "ComparisonResult",
    "StrategyComparator",
    "WalkForwardBacktester",
    "WalkForwardResult",
    "build_default_catalog",
]
