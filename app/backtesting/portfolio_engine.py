"""Portfolio-level event-driven backtester.

Runs multiple symbols/strategies in lockstep on a single chronological
clock, sharing one capital pool and enforcing portfolio-wide constraints
(max concurrent positions, max positions per sector) — the piece the
single-symbol BacktestEngine can't do on its own since it only ever sees
one instrument at a time.

At most one open position per symbol at a time (no averaging in).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time
from typing import TYPE_CHECKING

import structlog

from app.backtesting.engine import (
    FORCE_EXIT_TIME,
    BacktestMetrics,
    BacktestTrade,
    compute_metrics,
)
from app.backtesting.slippage import NoSlippage
from app.domain.enums import DirectionType
from app.indicators.atr import ATRIndicator

if TYPE_CHECKING:
    import pandas as pd

    from app.backtesting.position_sizing import PositionSizer
    from app.backtesting.slippage import SlippageModel
    from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)


@dataclass
class SymbolSpec:
    """One tradable instrument for the portfolio backtest."""

    symbol: str
    candles: pd.DataFrame
    strategy: BaseStrategy
    stock_id: str = ""
    sector: str = "UNKNOWN"


@dataclass
class PortfolioConstraints:
    max_total_positions: int = 10
    max_positions_per_sector: int | None = None


@dataclass
class _SymbolContext:
    """Precomputed, per-symbol run state."""

    candles: pd.DataFrame
    indicators: pd.DataFrame
    ts_to_idx: dict[datetime, int]
    warmup: int
    max_lookback: int


@dataclass
class PortfolioBacktestResult:
    trades: list[BacktestTrade] = field(default_factory=list)
    final_capital: float = 0.0
    initial_capital: float = 0.0
    metrics: BacktestMetrics | None = None
    metrics_by_symbol: dict[str, BacktestMetrics] = field(default_factory=dict)


class PortfolioBacktestEngine:
    """Event-driven backtester across multiple symbols with shared capital."""

    def __init__(
        self,
        constraints: PortfolioConstraints | None = None,
        sizer: PositionSizer | None = None,
        slippage_model: SlippageModel | None = None,
        force_exit_time: time = FORCE_EXIT_TIME,
        initial_capital: float = 1_000_000.0,
        default_quantity: int = 1,
    ) -> None:
        self._constraints = constraints or PortfolioConstraints()
        self._sizer = sizer
        self._slippage = slippage_model or NoSlippage()
        self._force_exit_time = force_exit_time
        self._initial_capital = initial_capital
        self._default_quantity = default_quantity
        self._atr = ATRIndicator()

    def run(self, symbols: list[SymbolSpec]) -> PortfolioBacktestResult:
        if not symbols:
            return PortfolioBacktestResult(
                initial_capital=self._initial_capital, final_capital=self._initial_capital
            )

        ctx = {spec.symbol: self._build_context(spec) for spec in symbols}
        master_clock = sorted(
            {ts for c in ctx.values() for ts in c.ts_to_idx}
        )

        capital = self._initial_capital
        open_positions: dict[str, BacktestTrade] = {}
        sector_open: dict[str, int] = {}
        all_trades: list[BacktestTrade] = []

        for ts in master_clock:
            candle_time = ts.time() if isinstance(ts, datetime) else None

            # ── Step 1: exits ────────────────────────────────────────
            for symbol, trade in list(open_positions.items()):
                c = ctx[symbol]
                idx = c.ts_to_idx.get(ts)
                if idx is None:
                    continue
                candle = c.candles.iloc[idx]
                closed = self._maybe_close(trade, candle, candle_time, ts)
                if closed:
                    capital += trade.net_pnl
                    sector_open[trade.sector] = sector_open.get(trade.sector, 0) - 1
                    del open_positions[symbol]
                    all_trades.append(trade)

            # ── Step 2: entries ─────────────────────────────────────
            for spec in symbols:
                symbol = spec.symbol
                c = ctx[symbol]
                idx = c.ts_to_idx.get(ts)
                if idx is None or symbol in open_positions:
                    continue
                if idx < c.warmup:
                    continue
                if len(open_positions) >= self._constraints.max_total_positions:
                    continue
                sector_cap = self._constraints.max_positions_per_sector
                if sector_cap is not None and sector_open.get(spec.sector, 0) >= sector_cap:
                    continue
                if candle_time and candle_time >= spec.strategy.config.latest_entry:
                    continue

                start = max(0, idx + 1 - c.max_lookback)
                window = c.candles.iloc[start : idx + 1]
                window_indicators = c.indicators.iloc[start : idx + 1]
                signals = spec.strategy.generate_signals(window, precomputed_indicators=window_indicators)
                if not signals:
                    continue
                signal = signals[0]

                quantity = (
                    self._sizer.size(
                        capital, signal.entry_price, signal.stop_loss,
                        atr=self._current_atr(window),
                    )
                    if self._sizer is not None
                    else self._default_quantity
                )
                if quantity <= 0:
                    continue

                candle = c.candles.iloc[idx]
                fill_price = self._slippage.apply(
                    signal.entry_price,
                    signal.direction,
                    is_entry=True,
                    candle_volume=float(candle.get("volume", 0.0)),
                    quantity=quantity,
                    candle_time=candle_time,
                )

                trade = BacktestTrade(
                    symbol=symbol,
                    direction=signal.direction,
                    strategy_id=spec.strategy.strategy_id,
                    entry_price=fill_price,
                    entry_time=ts if isinstance(ts, datetime) else datetime.now(),
                    stop_loss=signal.stop_loss,
                    target_price=signal.target_price,
                    quantity=quantity,
                    sector=spec.sector,
                )
                open_positions[symbol] = trade
                sector_open[spec.sector] = sector_open.get(spec.sector, 0) + 1

        # Force-close anything still open at the last candle each symbol saw.
        for symbol, trade in open_positions.items():
            c = ctx[symbol]
            last_candle = c.candles.iloc[-1]
            self._close(
                trade, last_candle["close"],
                self._last_datetime(c.candles), "end_of_data", last_candle,
            )
            capital += trade.net_pnl
            all_trades.append(trade)

        metrics = compute_metrics(all_trades, strategy_id="portfolio")
        metrics_by_symbol = {
            symbol: compute_metrics(
                [t for t in all_trades if t.symbol == symbol], strategy_id=symbol
            )
            for symbol in ctx
        }

        return PortfolioBacktestResult(
            trades=all_trades,
            final_capital=capital,
            initial_capital=self._initial_capital,
            metrics=metrics,
            metrics_by_symbol=metrics_by_symbol,
        )

    # ── Helpers ──────────────────────────────────────────────────────

    def _build_context(self, spec: SymbolSpec) -> _SymbolContext:
        candles = spec.candles.reset_index(drop=True)
        warmup = spec.strategy.config.warmup_candles
        indicators = spec.strategy._compute_indicators(candles)
        ts_to_idx = {ts: i for i, ts in enumerate(candles["timestamp"])}
        return _SymbolContext(
            candles=candles,
            indicators=indicators,
            ts_to_idx=ts_to_idx,
            warmup=warmup,
            max_lookback=max(warmup * 4, 200),
        )

    def _last_datetime(self, candles: pd.DataFrame) -> datetime:
        ts = candles.iloc[-1]["timestamp"]
        return ts if isinstance(ts, datetime) else datetime.now()

    def _current_atr(self, window: pd.DataFrame) -> float | None:
        """Latest ATR value over the lookback window, or None if not computable."""
        series = self._atr.compute(window)
        if series.empty:
            return None
        value = float(series.iloc[-1])
        return None if value != value else value  # NaN check without importing pandas

    def _maybe_close(
        self,
        trade: BacktestTrade,
        candle: pd.Series,
        candle_time: time | None,
        ts: datetime,
    ) -> bool:
        if candle_time and candle_time >= self._force_exit_time:
            self._close(trade, candle["close"], ts, "force_exit", candle)
            return True
        if trade.stop_loss is not None:
            if trade.direction == DirectionType.LONG and candle["low"] <= trade.stop_loss:
                self._close(trade, trade.stop_loss, ts, "stop_loss", candle)
                return True
            if trade.direction == DirectionType.SHORT and candle["high"] >= trade.stop_loss:
                self._close(trade, trade.stop_loss, ts, "stop_loss", candle)
                return True
        if trade.target_price is not None:
            if trade.direction == DirectionType.LONG and candle["high"] >= trade.target_price:
                self._close(trade, trade.target_price, ts, "target", candle)
                return True
            if trade.direction == DirectionType.SHORT and candle["low"] <= trade.target_price:
                self._close(trade, trade.target_price, ts, "target", candle)
                return True
        return False

    def _close(
        self,
        trade: BacktestTrade,
        exit_price: float,
        exit_time: datetime,
        reason: str,
        candle: pd.Series,
    ) -> None:
        from app.labels.cost_model import calculate_trade_cost

        fill_price = self._slippage.apply(
            exit_price,
            trade.direction,
            is_entry=False,
            candle_volume=float(candle.get("volume", 0.0)),
            quantity=trade.quantity,
            candle_time=candle["timestamp"].time() if isinstance(candle.get("timestamp"), datetime) else None,
        )
        trade.exit_price = fill_price
        trade.exit_time = exit_time
        trade.exit_reason = reason

        if trade.direction == DirectionType.LONG:
            trade.gross_pnl = (fill_price - trade.entry_price) * trade.quantity
        else:
            trade.gross_pnl = (trade.entry_price - fill_price) * trade.quantity

        trade.gross_return_pct = (
            trade.gross_pnl / (trade.entry_price * trade.quantity) * 100
            if trade.entry_price > 0 else 0.0
        )
        trade.cost = calculate_trade_cost(trade.entry_price, trade.quantity)
        trade.net_pnl = trade.gross_pnl - trade.cost.total
        trade.net_return_pct = (
            trade.net_pnl / (trade.entry_price * trade.quantity) * 100
            if trade.entry_price > 0 else 0.0
        )
