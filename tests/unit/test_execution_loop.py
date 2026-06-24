"""Tests for the ExecutionLoop — tick → signal → score → risk → size → fill."""

from datetime import datetime, time
from typing import NamedTuple

from app.backtesting.position_sizing import FixedQuantitySizer
from app.backtesting.slippage import NoSlippage
from app.core.constants import IST
from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.domain.risk import RiskLimits
from app.engine.broker.paper import PaperBroker
from app.engine.live.aggregator import TickAggregator
from app.engine.live.decision_log import DecisionAction, DecisionLog
from app.engine.live.loop import ExecutionLoop
from app.engine.live.score_filter import ScoreResult
from app.services.risk import RiskManager


def _t(h: int, m: int, s: int = 0) -> datetime:
    return datetime(2026, 6, 24, h, m, s, tzinfo=IST)


class _StubStrategy:
    """Emits one configurable signal whenever it is asked for signals."""

    def __init__(
        self,
        *,
        direction: DirectionType = DirectionType.LONG,
        stop_loss: float | None = 98.0,
        target_price: float | None = 104.0,
        emit: bool = True,
    ) -> None:
        self._direction = direction
        self._stop_loss = stop_loss
        self._target_price = target_price
        self._emit = emit

    def generate_signals(self, candles, features=None):
        if not self._emit or candles.empty:
            return []
        return [
            Signal(
                stock_id="1",
                symbol="RELIANCE",
                direction=self._direction,
                strategy_id=StrategyId.ORB,
                entry_price=100.0,
                stop_loss=self._stop_loss,
                target_price=self._target_price,
            )
        ]


class _RejectingFilter:
    def evaluate(self, signal, candles) -> ScoreResult:
        return ScoreResult(accepted=False, score=0.1, reason="low score")


class _UnstampedStrategy:
    """Like real strategies, returns a signal WITHOUT a symbol stamped."""

    def generate_signals(self, candles, features=None):
        if candles.empty:
            return []
        return [
            Signal(
                stock_id="1",
                symbol="",  # strategy leaves it blank; the loop must stamp it
                direction=DirectionType.LONG,
                strategy_id=StrategyId.ORB,
                entry_price=100.0,
                stop_loss=98.0,
                target_price=104.0,
            )
        ]


class Env(NamedTuple):
    loop: ExecutionLoop
    broker: PaperBroker
    risk: RiskManager
    log: DecisionLog


def _make_loop(
    *,
    strategy=None,
    sizer=None,
    limits=None,
    score_filter=None,
) -> Env:
    broker = PaperBroker(slippage_model=NoSlippage(), starting_capital=1_000_000.0)
    risk = RiskManager(limits or RiskLimits(), capital=1_000_000.0)
    log = DecisionLog()
    loop = ExecutionLoop(
        strategy=strategy or _StubStrategy(),
        broker=broker,
        risk=risk,
        sizer=sizer or FixedQuantitySizer(quantity=10),
        aggregator=TickAggregator(interval_minutes=5),
        score_filter=score_filter,
        decision_log=log,
        capital=1_000_000.0,
    )
    return Env(loop, broker, risk, log)


async def _drive_one_bar(loop, prices=(100.0, 100.0)):
    """Two ticks across a 5-min boundary so a bar closes and evaluation runs."""
    await loop.handle_tick("RELIANCE", prices[0], _t(9, 30, 1))
    await loop.handle_tick("RELIANCE", prices[1], _t(9, 35, 1))


class TestEntry:
    async def test_signal_on_bar_close_opens_a_position(self):
        env = _make_loop()
        await _drive_one_bar(env.loop)
        positions = await env.broker.get_positions()
        assert len(positions) == 1
        assert positions[0].symbol == "RELIANCE"
        assert positions[0].quantity == 10

    async def test_entry_is_logged_and_registered_with_risk(self):
        env = _make_loop()
        await _drive_one_bar(env.loop)
        assert env.risk.open_positions == 1
        actions = [r.action for r in env.log.records]
        assert DecisionAction.ENTERED in actions

    async def test_no_signal_means_no_position(self):
        env = _make_loop(strategy=_StubStrategy(emit=False))
        await _drive_one_bar(env.loop)
        assert await env.broker.get_positions() == []

    async def test_stamps_evaluated_symbol_onto_unstamped_signals(self):
        # Real strategies return signals with an empty symbol; the loop must
        # stamp the symbol it is evaluating, else the order has no mark price.
        env = _make_loop(strategy=_UnstampedStrategy())
        await _drive_one_bar(env.loop)
        positions = await env.broker.get_positions()
        assert len(positions) == 1
        assert positions[0].symbol == "RELIANCE"
        assert env.log.records[-1].action == DecisionAction.ENTERED

    async def test_does_not_pyramid_when_already_in_a_position(self):
        env = _make_loop()
        await _drive_one_bar(env.loop)
        # another bar closes with the same standing signal
        await env.loop.handle_tick("RELIANCE", 100.0, _t(9, 40, 1))
        positions = await env.broker.get_positions()
        assert len(positions) == 1
        assert positions[0].quantity == 10


class TestGating:
    async def test_risk_block_prevents_entry(self):
        env = _make_loop(limits=RiskLimits(max_positions=0))
        await _drive_one_bar(env.loop)
        assert await env.broker.get_positions() == []
        assert env.log.records[-1].action == DecisionAction.BLOCKED_RISK

    async def test_score_filter_block_prevents_entry(self):
        env = _make_loop(score_filter=_RejectingFilter())
        await _drive_one_bar(env.loop)
        assert await env.broker.get_positions() == []
        assert env.log.records[-1].action == DecisionAction.BLOCKED_SCORE

    async def test_zero_size_skips_entry(self):
        env = _make_loop(sizer=FixedQuantitySizer(quantity=0))
        await _drive_one_bar(env.loop)
        assert await env.broker.get_positions() == []
        assert env.log.records[-1].action == DecisionAction.NO_SIZE


class TestExits:
    async def test_stop_loss_exit_closes_position(self):
        env = _make_loop()
        await _drive_one_bar(env.loop)
        await env.loop.handle_tick("RELIANCE", 97.0, _t(9, 36, 0))  # below stop 98
        assert await env.broker.get_positions() == []
        assert any(r.action == DecisionAction.EXIT for r in env.log.records)

    async def test_target_exit_closes_position(self):
        env = _make_loop()
        await _drive_one_bar(env.loop)
        await env.loop.handle_tick("RELIANCE", 105.0, _t(9, 36, 0))  # above target 104
        assert await env.broker.get_positions() == []

    async def test_exit_registers_close_with_risk(self):
        env = _make_loop()
        await _drive_one_bar(env.loop)
        await env.loop.handle_tick("RELIANCE", 97.0, _t(9, 36, 0))
        assert env.risk.open_positions == 0
        assert env.risk.daily_pnl < 0  # closed at a loss

    async def test_exit_record_uses_market_time_not_wall_clock(self):
        # The decision log must reflect the market timestamp the loop was driven
        # with (so replay/backtest bucketing by date works), not the broker's
        # wall-clock fill time.
        env = _make_loop()
        await _drive_one_bar(env.loop)
        await env.loop.handle_tick("RELIANCE", 97.0, _t(9, 36, 0))
        exit_rec = next(
            r for r in env.log.records if r.action == DecisionAction.EXIT
        )
        assert exit_rec.timestamp == _t(9, 36, 0)

    async def test_short_position_stop_exit_on_rising_price(self):
        env = _make_loop(
            strategy=_StubStrategy(
                direction=DirectionType.SHORT, stop_loss=102.0, target_price=96.0
            ),
        )
        await _drive_one_bar(env.loop)
        pos = await env.broker.get_positions()
        assert pos[0].side.value == "SELL"
        await env.loop.handle_tick("RELIANCE", 103.0, _t(9, 36, 0))  # above short stop
        assert await env.broker.get_positions() == []


class TestSquareOff:
    async def test_square_off_all_closes_open_positions(self):
        env = _make_loop()
        await _drive_one_bar(env.loop)
        await env.loop.square_off_all(now=time(15, 15))
        assert await env.broker.get_positions() == []
        assert env.risk.open_positions == 0
        assert any(r.action == DecisionAction.EXIT for r in env.log.records)
