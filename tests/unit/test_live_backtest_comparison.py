"""Tests for LiveBacktestComparison — diff live paper results against a backtest."""

from datetime import datetime

from app.backtesting.engine import BacktestMetrics
from app.core.constants import IST
from app.domain.enums import DirectionType
from app.engine.live.comparison import LiveBacktestComparison
from app.engine.live.decision_log import DecisionAction, DecisionLog, DecisionRecord


def _exit(symbol: str, pnl: float) -> DecisionRecord:
    return DecisionRecord(
        timestamp=datetime(2026, 6, 24, 10, 0, tzinfo=IST),
        symbol=symbol,
        strategy_id="orb",
        direction=DirectionType.LONG,
        entry_price=100.0,
        action=DecisionAction.EXIT,
        pnl=pnl,
    )


class TestLiveSummary:
    def test_summarizes_closed_trades_from_exit_records(self):
        log = DecisionLog()
        log.record(_exit("RELIANCE", 100.0))
        log.record(_exit("TCS", -40.0))
        summary = LiveBacktestComparison.from_decision_log(log)
        assert summary.trades == 2
        assert summary.total_pnl == 60.0
        assert summary.wins == 1
        assert summary.win_rate == 0.5
        assert summary.avg_pnl == 30.0

    def test_ignores_non_exit_records(self):
        log = DecisionLog()
        log.record(
            DecisionRecord(
                timestamp=datetime(2026, 6, 24, 10, 0, tzinfo=IST),
                symbol="RELIANCE",
                strategy_id="orb",
                direction=DirectionType.LONG,
                entry_price=100.0,
                action=DecisionAction.ENTERED,
                quantity=10,
            )
        )
        log.record(_exit("RELIANCE", 50.0))
        assert LiveBacktestComparison.from_decision_log(log).trades == 1

    def test_empty_log_summary_has_no_division_error(self):
        summary = LiveBacktestComparison.from_decision_log(DecisionLog())
        assert summary.trades == 0
        assert summary.win_rate == 0.0
        assert summary.avg_pnl == 0.0


class TestBacktestSummary:
    def test_summarizes_backtest_metrics(self):
        metrics = BacktestMetrics(
            strategy_id="orb",
            total_trades=4,
            winning_trades=3,
            total_net_pnl=200.0,
        )
        summary = LiveBacktestComparison.from_backtest(metrics)
        assert summary.trades == 4
        assert summary.total_pnl == 200.0
        assert summary.wins == 3
        assert summary.win_rate == 0.75
        assert summary.avg_pnl == 50.0


class TestComparison:
    def test_report_carries_both_sides_and_deltas(self):
        log = DecisionLog()
        log.record(_exit("RELIANCE", 100.0))
        log.record(_exit("TCS", -40.0))  # live: 2 trades, 60 pnl, 0.5 win
        metrics = BacktestMetrics(
            strategy_id="orb",
            total_trades=2,
            winning_trades=2,
            total_net_pnl=150.0,  # backtest: 2 trades, 150 pnl, 1.0 win
        )
        report = LiveBacktestComparison.compare(log, metrics)
        assert report.live.total_pnl == 60.0
        assert report.backtest.total_pnl == 150.0
        assert report.pnl_delta == -90.0  # live - backtest
        assert report.trade_count_delta == 0
        assert report.win_rate_delta == -0.5
