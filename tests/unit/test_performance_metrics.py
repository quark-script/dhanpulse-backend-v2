"""Tests for performance metrics and evaluator."""

import math

import pandas as pd
import pytest

from app.ml.evaluation.evaluator import PerformanceEvaluator, PerformanceReport
from app.ml.evaluation.metrics import (
    avg_win_loss_ratio,
    calmar_ratio,
    expectancy,
    max_consecutive_losses,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    win_rate,
)


# --- Known returns for testing ---
MIXED_RETURNS = pd.Series([0.5, -0.3, 0.8, -0.2, 0.6, -0.1, 0.4, -0.5, 0.3, 0.7])
ALL_WINS = pd.Series([0.5, 0.3, 0.8, 0.2, 0.6])
ALL_LOSSES = pd.Series([-0.5, -0.3, -0.8, -0.2, -0.6])
EMPTY = pd.Series(dtype=float)
SINGLE = pd.Series([0.5])


class TestExpectancy:
    def test_mixed(self):
        result = expectancy(MIXED_RETURNS)
        assert result == pytest.approx(0.22, abs=0.01)

    def test_all_wins(self):
        assert expectancy(ALL_WINS) > 0

    def test_all_losses(self):
        assert expectancy(ALL_LOSSES) < 0

    def test_empty(self):
        assert expectancy(EMPTY) == 0.0


class TestProfitFactor:
    def test_mixed(self):
        result = profit_factor(MIXED_RETURNS)
        # Wins: 0.5+0.8+0.6+0.4+0.3+0.7 = 3.3, Losses: 0.3+0.2+0.1+0.5 = 1.1
        assert result == pytest.approx(3.0, abs=0.1)

    def test_all_wins(self):
        assert profit_factor(ALL_WINS) == float("inf")

    def test_all_losses(self):
        assert profit_factor(ALL_LOSSES) == 0.0

    def test_empty(self):
        assert profit_factor(EMPTY) == 0.0


class TestWinRate:
    def test_mixed(self):
        result = win_rate(MIXED_RETURNS)
        # 6 wins out of 10
        assert result == pytest.approx(0.6)

    def test_all_wins(self):
        assert win_rate(ALL_WINS) == 1.0

    def test_all_losses(self):
        assert win_rate(ALL_LOSSES) == 0.0

    def test_empty(self):
        assert win_rate(EMPTY) == 0.0


class TestAvgWinLossRatio:
    def test_mixed(self):
        result = avg_win_loss_ratio(MIXED_RETURNS)
        assert result > 1.0

    def test_all_wins(self):
        assert avg_win_loss_ratio(ALL_WINS) == float("inf")

    def test_all_losses(self):
        assert avg_win_loss_ratio(ALL_LOSSES) == 0.0


class TestMaxDrawdown:
    def test_mixed(self):
        result = max_drawdown(MIXED_RETURNS)
        assert result > 0

    def test_all_wins(self):
        # No drawdown when always winning
        assert max_drawdown(ALL_WINS) == 0.0

    def test_all_losses(self):
        result = max_drawdown(ALL_LOSSES)
        assert result > 0

    def test_empty(self):
        assert max_drawdown(EMPTY) == 0.0


class TestSharpeRatio:
    def test_positive_returns(self):
        result = sharpe_ratio(ALL_WINS)
        assert result > 0

    def test_negative_returns(self):
        result = sharpe_ratio(ALL_LOSSES)
        assert result < 0

    def test_empty(self):
        assert sharpe_ratio(EMPTY) == 0.0

    def test_zero_std(self):
        assert sharpe_ratio(pd.Series([0.1, 0.1, 0.1])) == 0.0


class TestSortinoRatio:
    def test_positive(self):
        result = sortino_ratio(MIXED_RETURNS)
        assert result > 0

    def test_all_wins(self):
        result = sortino_ratio(ALL_WINS)
        assert result == float("inf")


class TestMaxConsecutiveLosses:
    def test_mixed(self):
        # Losses at indices 1, 3, 5, 7 — all isolated
        result = max_consecutive_losses(MIXED_RETURNS)
        assert result == 1

    def test_streak(self):
        returns = pd.Series([0.5, -0.3, -0.2, -0.1, 0.4])
        assert max_consecutive_losses(returns) == 3

    def test_all_losses(self):
        assert max_consecutive_losses(ALL_LOSSES) == 5

    def test_empty(self):
        assert max_consecutive_losses(EMPTY) == 0


class TestCalmarRatio:
    def test_positive(self):
        result = calmar_ratio(MIXED_RETURNS)
        assert result > 0

    def test_all_wins(self):
        result = calmar_ratio(ALL_WINS)
        assert result == float("inf")

    def test_empty(self):
        assert calmar_ratio(EMPTY) == 0.0


class TestPerformanceEvaluator:
    def test_evaluate_returns_report(self):
        evaluator = PerformanceEvaluator()
        report = evaluator.evaluate(MIXED_RETURNS)
        assert isinstance(report, PerformanceReport)
        assert report.total_trades == 10
        assert report.expectancy > 0
        assert report.win_rate == pytest.approx(0.6)

    def test_to_dict(self):
        evaluator = PerformanceEvaluator()
        report = evaluator.evaluate(MIXED_RETURNS)
        d = report.to_dict()
        assert "total_trades" in d
        assert "expectancy" in d
        assert "sharpe_ratio" in d

    def test_to_markdown(self):
        evaluator = PerformanceEvaluator()
        report = evaluator.evaluate(MIXED_RETURNS)
        md = report.to_markdown()
        assert "Expectancy" in md
        assert "Profit Factor" in md
        assert "|" in md

    def test_passes_minimum_bars(self):
        evaluator = PerformanceEvaluator()
        report = evaluator.evaluate(MIXED_RETURNS)
        checks = report.passes_minimum_bars()
        assert "expectancy" in checks
        assert "profit_factor" in checks
        assert isinstance(checks["expectancy"], bool)

    def test_compare(self):
        evaluator = PerformanceEvaluator()
        r1 = evaluator.evaluate(MIXED_RETURNS)
        r2 = evaluator.evaluate(ALL_WINS)
        comparison = evaluator.compare({"mixed": r1, "all_wins": r2})
        assert isinstance(comparison, pd.DataFrame)
        assert "mixed" in comparison.index
        assert "all_wins" in comparison.index

    def test_total_return(self):
        evaluator = PerformanceEvaluator()
        report = evaluator.evaluate(MIXED_RETURNS)
        assert report.total_return_pct == pytest.approx(MIXED_RETURNS.sum())
