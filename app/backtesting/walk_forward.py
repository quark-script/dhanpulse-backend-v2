"""Walk-forward backtesting — run strategies on rolling time windows.

Uses the WalkForwardSplitter to generate train/val splits, then
backtests each strategy on each validation fold. Aggregates metrics
across folds for robust out-of-sample evaluation.
"""

from dataclasses import dataclass, field

import pandas as pd
import structlog

from app.backtesting.engine import BacktestEngine, BacktestMetrics, compute_metrics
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

        if timestamp_col not in candles.columns:
            raise ValueError(
                f"'{timestamp_col}' column required for walk-forward trade filtering"
            )

        for i, (train_idx, val_idx) in enumerate(splits):
            # Use train + val together so strategy has warmup context
            # but only count trades in val period
            all_idx = sorted(train_idx + val_idx)
            fold_candles = candles.iloc[all_idx].reset_index(drop=True)

            # Run backtest on the full fold
            raw_metrics = engine.run(fold_candles, symbol=symbol, stock_id=stock_id)

            # Filter to only trades that occurred in val period
            val_start_time = candles.iloc[val_idx[0]][timestamp_col]
            val_trades = [
                t for t in raw_metrics.trades
                if t.entry_time >= val_start_time
            ]

            # Recompute ALL metrics from filtered trades using shared function
            metrics = compute_metrics(val_trades, self._strategy.strategy_id)

            result.fold_metrics.append(metrics)
            logger.debug(
                "walk_forward_fold",
                fold=i + 1,
                trades=metrics.total_trades,
                net_return=round(metrics.avg_net_return_pct, 4),
            )

        # Aggregate across folds (weighted by trade count)
        result.n_folds = len(result.fold_metrics)
        result.total_trades = sum(m.total_trades for m in result.fold_metrics)
        result.total_net_pnl = sum(m.total_net_pnl for m in result.fold_metrics)
        result.total_costs = sum(m.total_costs for m in result.fold_metrics)

        active_folds = [m for m in result.fold_metrics if m.total_trades > 0]
        if active_folds:
            total_active_trades = sum(m.total_trades for m in active_folds)

            # Weighted averages by trade count
            result.avg_win_rate = (
                sum(m.winning_trades for m in active_folds)
                / total_active_trades * 100
            )
            result.avg_net_return_pct = (
                sum(m.avg_net_return_pct * m.total_trades for m in active_folds)
                / total_active_trades
            )

            # Profit factor: aggregate wins/losses across folds
            total_wins = sum(
                sum(t.net_pnl for t in m.trades if t.net_pnl > 0)
                for m in active_folds
            )
            total_losses = abs(sum(
                sum(t.net_pnl for t in m.trades if t.net_pnl < 0)
                for m in active_folds
            ))
            result.avg_profit_factor = (
                total_wins / total_losses if total_losses > 0 else float("inf")
            )

            fold_returns = [m.avg_net_return_pct for m in active_folds]
            result.best_fold_return_pct = max(fold_returns)
            result.worst_fold_return_pct = min(fold_returns)
            result.folds_with_positive_expectancy = sum(
                1 for m in active_folds if m.expectancy > 0
            )

        return result
