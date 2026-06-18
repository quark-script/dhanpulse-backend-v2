"""Event-driven backtesting engine.

Processes candle data chronologically, feeds candles to strategies,
simulates trade execution with the Indian cost model, and tracks
performance metrics.

Key design decisions:
  - One candle at a time (no lookahead bias)
  - Cost model applied to every trade
  - Stop loss and target monitoring on each candle
  - Forced exit at 3:15 PM IST (intraday constraint)
  - Supports walk-forward by accepting date ranges
"""

from dataclasses import dataclass, field
from datetime import datetime, time

import pandas as pd
import structlog

from app.backtesting.position_sizing import PositionSizer
from app.backtesting.slippage import NoSlippage, SlippageModel
from app.domain.enums import DirectionType, OrderSide, StrategyId
from app.domain.portfolio import Trade
from app.domain.strategy import StrategyResult
from app.indicators.atr import ATRIndicator
from app.labels.cost_model import CostBreakdown, calculate_trade_cost
from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)

FORCE_EXIT_TIME = time(15, 15)
DEFAULT_QUANTITY = 1  # shares per trade for backtesting


@dataclass
class BacktestTrade:
    """Internal trade record during backtesting."""

    symbol: str
    direction: DirectionType
    strategy_id: str
    entry_price: float
    entry_time: datetime
    stop_loss: float | None = None
    target_price: float | None = None
    exit_price: float | None = None
    exit_time: datetime | None = None
    exit_reason: str = ""
    quantity: int = DEFAULT_QUANTITY
    cost: CostBreakdown | None = None
    gross_pnl: float = 0.0
    net_pnl: float = 0.0
    gross_return_pct: float = 0.0
    net_return_pct: float = 0.0
    sector: str = ""

    @property
    def is_open(self) -> bool:
        return self.exit_price is None


@dataclass
class BacktestMetrics:
    """Summary performance metrics from a backtest run."""

    strategy_id: str
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    total_gross_pnl: float = 0.0
    total_net_pnl: float = 0.0
    total_costs: float = 0.0
    avg_gross_return_pct: float = 0.0
    avg_net_return_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0  # avg net return per trade
    sharpe_approx: float = 0.0
    max_consecutive_losses: int = 0
    avg_trade_duration_candles: int = 0
    trades: list[BacktestTrade] = field(default_factory=list)


class BacktestEngine:
    """Event-driven backtesting simulator.

    Usage:
        engine = BacktestEngine(strategy, quantity=100)
        metrics = engine.run(candles_df)
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        quantity: int = DEFAULT_QUANTITY,
        max_open_trades: int = 1,
        force_exit_time: time = FORCE_EXIT_TIME,
        slippage_model: SlippageModel | None = None,
        sizer: PositionSizer | None = None,
        initial_capital: float = 1_000_000.0,
    ) -> None:
        self._strategy = strategy
        self._quantity = quantity
        self._max_open_trades = max_open_trades
        self._force_exit_time = force_exit_time
        self._slippage = slippage_model or NoSlippage()
        self._sizer = sizer
        self._capital = initial_capital
        self._atr = ATRIndicator()
        self._log = logger.bind(strategy_id=strategy.strategy_id)

    def run(
        self,
        candles: pd.DataFrame,
        symbol: str = "BACKTEST",
        stock_id: str = "",
    ) -> BacktestMetrics:
        """Run backtest over candle data.

        Args:
            candles: Full OHLCV DataFrame with 'timestamp' column.
                     Must be sorted by time, ascending.
            symbol: Symbol name for trade records.
            stock_id: Stock ID for trade records.

        Returns:
            BacktestMetrics with trade list and performance summary.
        """
        if candles.empty:
            return BacktestMetrics(strategy_id=self._strategy.strategy_id)

        trades: list[BacktestTrade] = []
        open_trades: list[BacktestTrade] = []
        warmup = self._strategy.config.warmup_candles

        # Pre-compute indicators once on full dataset — O(n) instead of O(n²).
        # Slice per iteration so each call to generate_signals gets the correct
        # historical view without recomputing from scratch.
        full_indicators = self._strategy._compute_indicators(candles)
        max_lookback = max(warmup * 4, 200)

        for i in range(warmup, len(candles)):
            current_candle = candles.iloc[i]
            candle_time = self._extract_time(current_candle)
            start = max(0, i + 1 - max_lookback)
            window = candles.iloc[start : i + 1]
            window_indicators = full_indicators.iloc[start : i + 1]

            # Step 1: Check exits on open trades
            closed = self._check_exits(open_trades, current_candle, candle_time)
            for trade in closed:
                open_trades.remove(trade)
                trades.append(trade)

            # Step 2: Generate new signals (only if we have capacity)
            if len(open_trades) < self._max_open_trades:
                signals = self._strategy.generate_signals(window, precomputed_indicators=window_indicators)
                for signal in signals:
                    if len(open_trades) >= self._max_open_trades:
                        break
                    # Don't enter if too late in the day
                    if candle_time and candle_time >= self._strategy.config.latest_entry:
                        continue

                    quantity = (
                        self._sizer.size(
                            self._capital, signal.entry_price, signal.stop_loss,
                            atr=self._current_atr(window),
                        )
                        if self._sizer is not None
                        else self._quantity
                    )
                    if quantity <= 0:
                        continue

                    fill_price = self._slippage.apply(
                        signal.entry_price,
                        signal.direction,
                        is_entry=True,
                        candle_volume=float(current_candle.get("volume", 0.0)),
                        quantity=quantity,
                        candle_time=candle_time,
                    )

                    trade = BacktestTrade(
                        symbol=symbol,
                        direction=signal.direction,
                        strategy_id=self._strategy.strategy_id,
                        entry_price=fill_price,
                        entry_time=self._extract_datetime(current_candle),
                        stop_loss=signal.stop_loss,
                        target_price=signal.target_price,
                        quantity=quantity,
                    )
                    open_trades.append(trade)

        # Close any remaining open trades at last candle's close
        last_candle = candles.iloc[-1]
        for trade in open_trades:
            self._close_trade(
                trade, last_candle["close"],
                self._extract_datetime(last_candle), "end_of_data",
                candle=last_candle,
            )
            trades.append(trade)

        return self._compute_metrics(trades)

    # ── Exit checking ────────────────────────────────────────────────

    def _check_exits(
        self,
        open_trades: list[BacktestTrade],
        candle: pd.Series,
        candle_time: time | None,
    ) -> list[BacktestTrade]:
        """Check stop loss, target, and time exits for all open trades."""
        closed: list[BacktestTrade] = []
        ts = self._extract_datetime(candle)

        for trade in open_trades:
            # Force exit at end of day
            if candle_time and candle_time >= self._force_exit_time:
                self._close_trade(trade, candle["close"], ts, "force_exit", candle=candle)
                closed.append(trade)
                continue

            # Stop loss hit
            if trade.stop_loss is not None:
                if (trade.direction == DirectionType.LONG and candle["low"] <= trade.stop_loss):
                    self._close_trade(trade, trade.stop_loss, ts, "stop_loss", candle=candle)
                    closed.append(trade)
                    continue
                if (trade.direction == DirectionType.SHORT and candle["high"] >= trade.stop_loss):
                    self._close_trade(trade, trade.stop_loss, ts, "stop_loss", candle=candle)
                    closed.append(trade)
                    continue

            # Target hit
            if trade.target_price is not None:
                if (trade.direction == DirectionType.LONG and candle["high"] >= trade.target_price):
                    self._close_trade(trade, trade.target_price, ts, "target", candle=candle)
                    closed.append(trade)
                    continue
                if (trade.direction == DirectionType.SHORT and candle["low"] <= trade.target_price):
                    self._close_trade(trade, trade.target_price, ts, "target", candle=candle)
                    closed.append(trade)
                    continue

        return closed

    def _close_trade(
        self,
        trade: BacktestTrade,
        exit_price: float,
        exit_time: datetime,
        reason: str,
        candle: pd.Series | None = None,
    ) -> None:
        """Close a trade and compute PnL with costs."""
        fill_price = self._slippage.apply(
            exit_price,
            trade.direction,
            is_entry=False,
            candle_volume=float(candle.get("volume", 0.0)) if candle is not None else 0.0,
            quantity=trade.quantity,
            candle_time=self._extract_time(candle) if candle is not None else None,
        )
        trade.exit_price = fill_price
        trade.exit_time = exit_time
        trade.exit_reason = reason

        # Gross PnL
        if trade.direction == DirectionType.LONG:
            trade.gross_pnl = (fill_price - trade.entry_price) * trade.quantity
        else:
            trade.gross_pnl = (trade.entry_price - fill_price) * trade.quantity

        trade.gross_return_pct = (
            trade.gross_pnl / (trade.entry_price * trade.quantity) * 100
            if trade.entry_price > 0 else 0.0
        )

        # Costs
        trade.cost = calculate_trade_cost(trade.entry_price, trade.quantity)
        trade.net_pnl = trade.gross_pnl - trade.cost.total
        trade.net_return_pct = (
            trade.net_pnl / (trade.entry_price * trade.quantity) * 100
            if trade.entry_price > 0 else 0.0
        )

        if self._sizer is not None:
            self._capital += trade.net_pnl

    # ── Helpers ──────────────────────────────────────────────────────

    def _extract_time(self, candle: pd.Series) -> time | None:
        if "timestamp" in candle.index:
            ts = candle["timestamp"]
            if isinstance(ts, datetime):
                return ts.time()
            if isinstance(ts, pd.Timestamp):
                return ts.time()
        return None

    def _extract_datetime(self, candle: pd.Series) -> datetime:
        if "timestamp" in candle.index:
            ts = candle["timestamp"]
            if isinstance(ts, (datetime, pd.Timestamp)):
                return ts if isinstance(ts, datetime) else ts.to_pydatetime()
        return datetime.now()

    def _current_atr(self, window: pd.DataFrame) -> float | None:
        """Latest ATR value over the lookback window, or None if not computable."""
        series = self._atr.compute(window)
        if series.empty or pd.isna(series.iloc[-1]):
            return None
        return float(series.iloc[-1])

    # ── Metrics computation ──────────────────────────────────────────

    def _compute_metrics(self, trades: list[BacktestTrade]) -> BacktestMetrics:
        return compute_metrics(trades, self._strategy.strategy_id)


def compute_metrics(trades: list[BacktestTrade], strategy_id: str = "") -> BacktestMetrics:
    """Compute summary metrics from completed trades.

    Standalone function so it can be reused by walk-forward runner.
    """
    metrics = BacktestMetrics(
        strategy_id=strategy_id,
        trades=trades,
    )

    if not trades:
        return metrics

    metrics.total_trades = len(trades)
    metrics.winning_trades = sum(1 for t in trades if t.net_pnl > 0)
    metrics.losing_trades = sum(1 for t in trades if t.net_pnl < 0)
    metrics.win_rate = (
        metrics.winning_trades / metrics.total_trades * 100
        if metrics.total_trades > 0 else 0.0
    )

    metrics.total_gross_pnl = sum(t.gross_pnl for t in trades)
    metrics.total_net_pnl = sum(t.net_pnl for t in trades)
    metrics.total_costs = sum(t.cost.total for t in trades if t.cost)

    returns = [t.net_return_pct for t in trades]
    metrics.avg_net_return_pct = sum(returns) / len(returns) if returns else 0.0
    gross_returns = [t.gross_return_pct for t in trades]
    metrics.avg_gross_return_pct = (
        sum(gross_returns) / len(gross_returns) if gross_returns else 0.0
    )

    # Expectancy = average net PnL per trade (currency, not percentage)
    metrics.expectancy = metrics.total_net_pnl / metrics.total_trades

    # Profit factor
    net_wins = sum(t.net_pnl for t in trades if t.net_pnl > 0)
    net_losses = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0))
    metrics.profit_factor = (
        net_wins / net_losses if net_losses > 0 else float("inf")
    )

    # Max drawdown (equity curve)
    metrics.max_drawdown_pct = _compute_max_drawdown(trades)

    # Max consecutive losses
    metrics.max_consecutive_losses = _compute_max_consecutive_losses(trades)

    # Approximate Sharpe (annualized, 252 trading days)
    if len(returns) > 1:
        import numpy as np
        ret_array = np.array(returns)
        mean_ret = ret_array.mean()
        std_ret = ret_array.std(ddof=1)
        if std_ret > 0:
            per_trade_sharpe = mean_ret / std_ret
            metrics.sharpe_approx = round(per_trade_sharpe * (252 ** 0.5), 2)

    return metrics


def _compute_max_drawdown(trades: list[BacktestTrade]) -> float:
    """Compute max drawdown as percentage from equity curve.

    Uses initial capital as reference when equity never goes positive.
    """
    if not trades:
        return 0.0

    # Use average trade value as reference capital
    initial_capital = sum(
        t.entry_price * t.quantity for t in trades
    ) / len(trades)

    equity = 0.0
    peak = 0.0
    max_dd = 0.0

    for trade in trades:
        equity += trade.net_pnl
        peak = max(peak, equity)
        dd = peak - equity
        max_dd = max(max_dd, dd)

    if max_dd == 0:
        return 0.0

    # Express as percentage of peak, or initial capital if peak is 0
    reference = peak if peak > 0 else initial_capital
    return round(max_dd / reference * 100, 2)


def _compute_max_consecutive_losses(trades: list[BacktestTrade]) -> int:
    current_streak = 0
    max_streak = 0
    for trade in trades:
        if trade.net_pnl < 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0
    return max_streak
