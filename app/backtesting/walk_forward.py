"""Walk-forward backtesting — run strategies on rolling time windows.

Uses the WalkForwardSplitter to generate train/val splits, then
backtests each strategy on each validation fold. Aggregates metrics
across folds for robust out-of-sample evaluation.
"""

from dataclasses import dataclass, field

import pandas as pd
import structlog

from app.backtesting.engine import BacktestEngine, BacktestMetrics
from app.ml.dataset.splitter import WalkForwardSplitter
from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)


@dataclass
class WalkForwardResult:
    """Aggregated metrics across walk-forward folds."""

    strategy_id: str
    n_folds: int = 0
    fold_metrics: list[BacktestMetrics] = field(default_factory=list)

    # Aggregated
    total_trades: int = 0
    avg_win_rate: float = 0.0
    avg_net_return_pct: float = 0.0
    avg_profit_factor: float = 0.0
    total_net_pnl: float = 0.0
    total_costs: float = 0.0
    worst_fold_return_pct: float = 0.0
    best_fold_return_pct: float = 0.0
    folds_with_positive_expectancy: int = 0

    def summary(self) -> str:
        lines = [
            f"Walk-Forward: {self.strategy_id} ({self.n_folds} folds)",
            f"  Total trades:    {self.total_trades}",
            f"  Avg win rate:    {self.avg_win_rate:.1f}%",
            f"  Avg net return:  {self.avg_net_return_pct:.4f}%",
            f"  Avg profit fac:  {self.avg_profit_factor:.2f}",
            f"  Total net PnL:   {self.total_net_pnl:.2f}",
            f"  Total costs:     {self.total_costs:.2f}",
            f"  Best fold:       {self.best_fold_return_pct:.4f}%",
            f"  Worst fold:      {self.worst_fold_return_pct:.4f}%",
            f"  +EV folds:       {self.folds_with_positive_expectancy}/{self.n_folds}",
        ]
        return "\n".join(lines)


class WalkForwardBacktester:
    """Run a strategy across walk-forward folds.

    Usage:
        wf = WalkForwardBacktester(
            strategy, train_days=30, val_days=10,
        )
        result = wf.run(candles)
        print(result.summary())
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        train_days: int = 30,
        val_days: int = 10,
        purge_days: int = 1,
        quantity: int = 1,
        max_open_trades: int = 1,
    ) -> None:
        self._strategy = strategy
        self._splitter = WalkForwardSplitter(
            train_days=train_days,
            val_days=val_days,
            purge_days=purge_days,
        )
        self._quantity = quantity
        self._max_open_trades = max_open_trades

    def run(
        self,
        candles: pd.DataFrame,
        symbol: str = "BACKTEST",
        stock_id: str = "",
        timestamp_col: str = "timestamp",
    ) -> WalkForwardResult:
        """Run walk-forward backtest.

        The train fold is used for warmup context only (not for trading).
        The val fold is the out-of-sample period where trades are executed.
        """
        result = WalkForwardResult(strategy_id=self._strategy.strategy_id)

        splits = self._splitter.split(candles, timestamp_col=timestamp_col)
        if not splits:
            logger.warning("no_walk_forward_splits", strategy=self._strategy.strategy_id)
            return result

        engine = BacktestEngine(
            self._strategy,
            quantity=self._quantity,
            max_open_trades=self._max_open_trades,
        )

        for i, (train_idx, val_idx) in enumerate(splits):
            # Use train + val together so strategy has warmup context
            # but only count trades in val period
            all_idx = sorted(train_idx + val_idx)
            fold_candles = candles.iloc[all_idx].reset_index(drop=True)

            # Run backtest on the full fold
            metrics = engine.run(fold_candles, symbol=symbol, stock_id=stock_id)

            # Filter to only trades that occurred in val period
            val_start_idx = len(train_idx)
            if "timestamp" in candles.columns:
                val_start_time = candles.iloc[val_idx[0]]["timestamp"]
                metrics.trades = [
                    t for t in metrics.trades
                    if t.entry_time >= val_start_time
                ]
                # Recompute metrics for filtered trades
                metrics.total_trades = len(metrics.trades)
                metrics.winning_trades = sum(1 for t in metrics.trades if t.net_pnl > 0)
                metrics.losing_trades = sum(1 for t in metrics.trades if t.net_pnl <= 0)
                metrics.win_rate = (
                    metrics.winning_trades / metrics.total_trades * 100
                    if metrics.total_trades > 0 else 0.0
                )
                metrics.total_net_pnl = sum(t.net_pnl for t in metrics.trades)
                metrics.total_costs = sum(
                    t.cost.total for t in metrics.trades if t.cost
                )
                returns = [t.net_return_pct for t in metrics.trades]
                metrics.avg_net_return_pct = (
                    sum(returns) / len(returns) if returns else 0.0
                )

            result.fold_metrics.append(metrics)
            logger.debug(
                "walk_forward_fold",
                fold=i + 1,
                trades=metrics.total_trades,
                net_return=round(metrics.avg_net_return_pct, 4),
            )

        # Aggregate across folds
        result.n_folds = len(result.fold_metrics)
        result.total_trades = sum(m.total_trades for m in result.fold_metrics)
        result.total_net_pnl = sum(m.total_net_pnl for m in result.fold_metrics)
        result.total_costs = sum(m.total_costs for m in result.fold_metrics)

        active_folds = [m for m in result.fold_metrics if m.total_trades > 0]
        if active_folds:
            result.avg_win_rate = (
                sum(m.win_rate for m in active_folds) / len(active_folds)
            )
            result.avg_net_return_pct = (
                sum(m.avg_net_return_pct for m in active_folds) / len(active_folds)
            )
            result.avg_profit_factor = (
                sum(m.profit_factor for m in active_folds) / len(active_folds)
            )
            fold_returns = [m.avg_net_return_pct for m in active_folds]
            result.best_fold_return_pct = max(fold_returns)
            result.worst_fold_return_pct = min(fold_returns)
            result.folds_with_positive_expectancy = sum(
                1 for m in active_folds if m.avg_net_return_pct > 0
            )

        return result
