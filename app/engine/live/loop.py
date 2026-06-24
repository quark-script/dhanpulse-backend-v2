"""Execution loop — the live intraday orchestrator.

Consumes ticks through a single entry point and runs the full pipeline:

    tick → mark book → exit checks → bar aggregation → (on bar close) strategy
    signals → ML score filter → risk check → position sizing → paper order →
    flush → reconcile closed trades back into the risk ledger and decision log.

The loop is deliberately decoupled from the live WebSocket: ``handle_tick``
takes plain values and ``on_dhan_tick`` is a thin adapter that resolves a Dhan
``TickData``'s security id to a symbol. That keeps the whole pipeline testable
with synthetic ticks and replayable for the #36 validation run.

Exits are managed by the loop itself (stop / target / forced square-off) rather
than resting bracket orders, which avoids the net-position flip a stray resting
stop would cause once its sibling target has already closed the position.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import TYPE_CHECKING

import structlog

from app.domain.enums import DirectionType, OrderSide, OrderStatus, OrderType
from app.engine.live.decision_log import DecisionAction, DecisionLog, DecisionRecord
from app.engine.live.score_filter import PassThroughScoreFilter

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from app.backtesting.position_sizing import PositionSizer
    from app.data_providers.dhan.security_map import SecurityMap
    from app.data_providers.dhan.websocket import TickData
    from app.domain.prediction import Signal
    from app.engine.broker.paper import PaperBroker
    from app.engine.live.aggregator import TickAggregator
    from app.engine.live.score_filter import ScoreFilter
    from app.interfaces.strategy import IStrategy
    from app.services.risk import RiskManager

logger = structlog.get_logger(__name__)


@dataclass
class _ActiveTrade:
    side: OrderSide
    quantity: int
    stop_loss: float | None
    target_price: float | None
    sector: str


class ExecutionLoop:
    """Drives strategy → score → risk → sizing → paper execution from ticks."""

    def __init__(
        self,
        *,
        strategy: IStrategy,
        broker: PaperBroker,
        risk: RiskManager,
        sizer: PositionSizer,
        aggregator: TickAggregator,
        score_filter: ScoreFilter | None = None,
        decision_log: DecisionLog | None = None,
        security_map: SecurityMap | None = None,
        capital: float = 1_000_000.0,
        sector_of: Callable[[str], str] | None = None,
    ) -> None:
        self._strategy = strategy
        self._broker = broker
        self._risk = risk
        self._sizer = sizer
        self._aggregator = aggregator
        self._score_filter = score_filter or PassThroughScoreFilter()
        self._log = decision_log or DecisionLog()
        self._security_map = security_map
        self._capital = capital
        self._sector_of = sector_of or (lambda _symbol: "UNKNOWN")

        self._active: dict[str, _ActiveTrade] = {}
        self._reconciled = 0  # count of broker.closed_trades already processed

    @property
    def decision_log(self) -> DecisionLog:
        return self._log

    def start_new_day(self) -> None:
        """Reset the risk ledger for a fresh session (clears daily P&L etc.)."""
        self._risk.start_new_day()

    # ── Tick intake ────────────────────────────────────────────────────

    async def on_dhan_tick(self, tick: TickData) -> None:
        """Adapter: resolve a Dhan tick's security id to a symbol, then handle."""
        if self._security_map is None:
            return
        info = self._security_map.get_by_security_id(str(tick.security_id))
        if info is None:
            logger.warning("unknown_security_id", security_id=tick.security_id)
            return
        await self.handle_tick(info.symbol, tick.ltp, tick.timestamp, tick.volume)

    async def handle_tick(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
        cumulative_volume: int = 0,
    ) -> None:
        """Core entry point: mark, check exits, aggregate, evaluate, flush."""
        self._broker.update_price(symbol, price)
        await self._check_exits(symbol, price)

        closed = self._aggregator.add_tick(symbol, price, timestamp, cumulative_volume)
        if closed is not None:
            await self._evaluate(symbol, now=timestamp)

        await self._broker.flush()
        await self._reconcile_closed(timestamp)

    # ── Evaluation ─────────────────────────────────────────────────────

    async def _evaluate(self, symbol: str, *, now: datetime) -> None:
        candles = self._aggregator.candles(symbol)
        for signal in self._strategy.generate_signals(candles):
            # Strategies generate signals without knowing which symbol they are
            # being run on (the backtest engine stamps it too); attach the
            # evaluated symbol so the order has a mark price.
            if not signal.symbol:
                signal = signal.model_copy(update={"symbol": symbol})
            await self._handle_signal(signal, candles, now=now)

    async def _handle_signal(
        self, signal: Signal, candles: pd.DataFrame, *, now: datetime
    ) -> None:
        symbol = signal.symbol
        if symbol in self._active:
            return  # already in a position — no pyramiding

        score = self._score_filter.evaluate(signal, candles)
        if not score.accepted:
            self._record(signal, now, DecisionAction.BLOCKED_SCORE, score.reason,
                         ml_score=score.score)
            return
        signal.ml_score = score.score

        sector = self._sector_of(symbol)
        check = self._risk.check(signal, sector=sector, now=now)
        if not check.passed:
            self._record(signal, now, DecisionAction.BLOCKED_RISK, check.reason or "",
                         ml_score=score.score)
            return

        qty = self._sizer.size(
            self._capital, signal.entry_price, signal.stop_loss, self._atr(candles)
        )
        if check.max_position_size is not None:
            qty = min(qty, check.max_position_size)
        if qty <= 0:
            self._record(signal, now, DecisionAction.NO_SIZE, "sizer returned 0",
                         ml_score=score.score)
            return

        side = OrderSide.BUY if signal.direction == DirectionType.LONG else OrderSide.SELL
        order_id = await self._broker.place_order(
            symbol, side.value, qty, OrderType.MARKET.value
        )
        if await self._broker.get_order_status(order_id) == OrderStatus.REJECTED:
            self._record(signal, now, DecisionAction.REJECTED, "broker rejected order",
                         ml_score=score.score, order_id=order_id)
            return

        self._risk.register_open(sector)
        self._active[symbol] = _ActiveTrade(
            side=side,
            quantity=qty,
            stop_loss=signal.stop_loss,
            target_price=signal.target_price,
            sector=sector,
        )
        self._record(signal, now, DecisionAction.ENTERED, "entered",
                     ml_score=score.score, quantity=qty, order_id=order_id)

    # ── Exits ──────────────────────────────────────────────────────────

    async def _check_exits(self, symbol: str, price: float) -> None:
        active = self._active.get(symbol)
        if active is None:
            return
        if self._breached(active, price):
            await self._close(symbol, active)

    def _breached(self, active: _ActiveTrade, price: float) -> bool:
        if active.side == OrderSide.BUY:  # long
            if active.stop_loss is not None and price <= active.stop_loss:
                return True
            if active.target_price is not None and price >= active.target_price:
                return True
        else:  # short
            if active.stop_loss is not None and price >= active.stop_loss:
                return True
            if active.target_price is not None and price <= active.target_price:
                return True
        return False

    async def _close(self, symbol: str, active: _ActiveTrade) -> None:
        closing_side = (
            OrderSide.SELL if active.side == OrderSide.BUY else OrderSide.BUY
        )
        await self._broker.place_order(
            symbol, closing_side.value, active.quantity, OrderType.MARKET.value
        )
        del self._active[symbol]

    async def square_off_all(self, *, now: time | datetime) -> None:
        """Close every open position at market — the 3:15 PM squareoff deadline."""
        for symbol, active in list(self._active.items()):
            await self._close(symbol, active)
        await self._broker.flush()
        ts = now if isinstance(now, datetime) else datetime.combine(
            datetime.now().date(), now
        )
        await self._reconcile_closed(ts)

    # ── Reconciliation ─────────────────────────────────────────────────

    async def _reconcile_closed(self, timestamp: datetime) -> None:
        """Fold newly-closed broker trades into the risk ledger + decision log."""
        trades = self._broker.closed_trades
        for trade in trades[self._reconciled :]:
            sector = self._sector_of(trade.symbol)
            self._risk.register_close(trade.pnl or 0.0, sector)
            self._log.record(
                DecisionRecord(
                    # Market time the loop was driven with, not the broker's
                    # wall-clock fill time — keeps replay date-bucketing correct.
                    timestamp=timestamp,
                    symbol=trade.symbol,
                    strategy_id=trade.strategy_id or "",
                    direction=(
                        DirectionType.LONG
                        if trade.side == OrderSide.BUY
                        else DirectionType.SHORT
                    ),
                    entry_price=trade.entry_price,
                    action=DecisionAction.EXIT,
                    reason="position closed",
                    quantity=trade.quantity,
                    pnl=trade.pnl,
                )
            )
        self._reconciled = len(trades)

    # ── Helpers ────────────────────────────────────────────────────────

    def _atr(self, candles: pd.DataFrame) -> float | None:
        for col in ("atr_14", "atr"):
            if col in candles.columns and not candles.empty:
                return float(candles.iloc[-1][col])
        return None

    def _record(
        self,
        signal: Signal,
        now: datetime,
        action: DecisionAction,
        reason: str,
        *,
        ml_score: float | None = None,
        quantity: int = 0,
        order_id: str | None = None,
    ) -> None:
        self._log.record(
            DecisionRecord(
                timestamp=now,
                symbol=signal.symbol,
                strategy_id=signal.strategy_id.value,
                direction=signal.direction,
                entry_price=signal.entry_price,
                action=action,
                reason=reason,
                ml_score=ml_score,
                quantity=quantity,
                order_id=order_id,
            )
        )
