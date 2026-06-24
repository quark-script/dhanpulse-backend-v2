"""Live-vs-backtest comparison — does paper trading track the backtest?

Reduces both the live decision trail and a backtest run to the same small set of
realized-trade metrics (count, total net PnL, win rate, average PnL) and reports
the deltas. A large gap flags slippage/latency/data differences between the
simulated backtest and live paper execution.

Scope: this module ships the report generator. The actual multi-month run that
feeds it real data is issue #36.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.engine.live.decision_log import DecisionAction

if TYPE_CHECKING:
    from app.backtesting.engine import BacktestMetrics
    from app.engine.live.decision_log import DecisionLog


@dataclass
class SideSummary:
    """Realized-trade metrics for one side (live or backtest)."""

    trades: int
    total_pnl: float
    wins: int
    win_rate: float
    avg_pnl: float

    @classmethod
    def of(cls, total_pnl: float, trades: int, wins: int) -> SideSummary:
        return cls(
            trades=trades,
            total_pnl=total_pnl,
            wins=wins,
            win_rate=(wins / trades) if trades else 0.0,
            avg_pnl=(total_pnl / trades) if trades else 0.0,
        )


@dataclass
class ComparisonReport:
    live: SideSummary
    backtest: SideSummary
    pnl_delta: float  # live - backtest
    trade_count_delta: int
    win_rate_delta: float


class LiveBacktestComparison:
    """Builds a ComparisonReport from a live DecisionLog and a BacktestMetrics."""

    @staticmethod
    def from_decision_log(log: DecisionLog) -> SideSummary:
        exits = [r for r in log.records if r.action == DecisionAction.EXIT]
        pnls = [r.pnl or 0.0 for r in exits]
        wins = sum(1 for p in pnls if p > 0)
        return SideSummary.of(sum(pnls), len(exits), wins)

    @staticmethod
    def from_backtest(metrics: BacktestMetrics) -> SideSummary:
        return SideSummary.of(
            metrics.total_net_pnl, metrics.total_trades, metrics.winning_trades
        )

    @classmethod
    def compare(cls, log: DecisionLog, metrics: BacktestMetrics) -> ComparisonReport:
        live = cls.from_decision_log(log)
        backtest = cls.from_backtest(metrics)
        return ComparisonReport(
            live=live,
            backtest=backtest,
            pnl_delta=live.total_pnl - backtest.total_pnl,
            trade_count_delta=live.trades - backtest.trades,
            win_rate_delta=live.win_rate - backtest.win_rate,
        )
