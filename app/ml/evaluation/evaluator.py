"""Performance evaluator and report for trading strategies."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from app.ml.evaluation import metrics

# Minimum bars from IMPLEMENTATION_PLAN.md
MINIMUM_BARS = {
    "expectancy": 0.0,
    "profit_factor": 1.3,
    "win_rate": 0.45,
    "avg_win_loss_ratio": 1.2,
    "max_drawdown_pct": 10.0,  # max allowed
    "sharpe_ratio": 1.0,
    "max_consecutive_losses": 8,  # max allowed
}


@dataclass
class PerformanceReport:
    total_trades: int
    expectancy: float
    profit_factor: float
    win_rate: float
    avg_win_loss_ratio: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_consecutive_losses: int
    calmar_ratio: float
    total_return_pct: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "| Metric | Value | Target | Pass |",
            "|--------|-------|--------|------|",
        ]
        checks = self.passes_minimum_bars()
        rows = [
            ("Expectancy", f"{self.expectancy:.4f}%", "> 0%", checks["expectancy"]),
            ("Profit Factor", f"{self.profit_factor:.2f}", "> 1.3", checks["profit_factor"]),
            ("Win Rate", f"{self.win_rate:.1%}", "> 45%", checks["win_rate"]),
            ("Avg Win/Loss", f"{self.avg_win_loss_ratio:.2f}", "> 1.2", checks["avg_win_loss_ratio"]),
            ("Max Drawdown", f"{self.max_drawdown_pct:.2f}%", "< 10%", checks["max_drawdown_pct"]),
            ("Sharpe Ratio", f"{self.sharpe_ratio:.2f}", "> 1.0", checks["sharpe_ratio"]),
            ("Sortino Ratio", f"{self.sortino_ratio:.2f}", "-", True),
            ("Max Consec Losses", f"{self.max_consecutive_losses}", "< 8", checks["max_consecutive_losses"]),
            ("Calmar Ratio", f"{self.calmar_ratio:.2f}", "-", True),
            ("Total Return", f"{self.total_return_pct:.2f}%", "-", True),
            ("Total Trades", f"{self.total_trades}", "-", True),
        ]
        for name, val, target, passed in rows:
            mark = "Y" if passed else "N"
            lines.append(f"| {name} | {val} | {target} | {mark} |")
        return "\n".join(lines)

    def passes_minimum_bars(self) -> dict[str, bool]:
        return {
            "expectancy": self.expectancy > MINIMUM_BARS["expectancy"],
            "profit_factor": self.profit_factor > MINIMUM_BARS["profit_factor"],
            "win_rate": self.win_rate > MINIMUM_BARS["win_rate"],
            "avg_win_loss_ratio": self.avg_win_loss_ratio > MINIMUM_BARS["avg_win_loss_ratio"],
            "max_drawdown_pct": self.max_drawdown_pct < MINIMUM_BARS["max_drawdown_pct"],
            "sharpe_ratio": self.sharpe_ratio > MINIMUM_BARS["sharpe_ratio"],
            "max_consecutive_losses": self.max_consecutive_losses < MINIMUM_BARS["max_consecutive_losses"],
        }


class PerformanceEvaluator:
    """Compute all trading metrics from a series of per-trade returns."""

    def evaluate(self, returns: pd.Series) -> PerformanceReport:
        return PerformanceReport(
            total_trades=len(returns),
            expectancy=metrics.expectancy(returns),
            profit_factor=metrics.profit_factor(returns),
            win_rate=metrics.win_rate(returns),
            avg_win_loss_ratio=metrics.avg_win_loss_ratio(returns),
            max_drawdown_pct=metrics.max_drawdown(returns),
            sharpe_ratio=metrics.sharpe_ratio(returns),
            sortino_ratio=metrics.sortino_ratio(returns),
            max_consecutive_losses=metrics.max_consecutive_losses(returns),
            calmar_ratio=metrics.calmar_ratio(returns),
            total_return_pct=float(returns.sum()),
        )

    def compare(
        self, reports: dict[str, PerformanceReport]
    ) -> pd.DataFrame:
        """Side-by-side comparison table."""
        data = {name: report.to_dict() for name, report in reports.items()}
        return pd.DataFrame(data).T
