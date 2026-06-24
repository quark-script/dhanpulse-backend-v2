"""Tests for the DecisionLog — structured record of every live trading decision."""

from datetime import datetime

from app.core.constants import IST
from app.domain.enums import DirectionType
from app.engine.live.decision_log import DecisionAction, DecisionLog, DecisionRecord


def _record(action: DecisionAction, **kw) -> DecisionRecord:
    base = dict(
        timestamp=datetime(2026, 6, 24, 9, 35, tzinfo=IST),
        symbol="RELIANCE",
        strategy_id="orb",
        direction=DirectionType.LONG,
        entry_price=100.0,
        action=action,
        reason="",
    )
    base.update(kw)
    return DecisionRecord(**base)


class TestDecisionLog:
    def test_records_are_appended_in_order(self):
        log = DecisionLog()
        log.record(_record(DecisionAction.ENTERED, quantity=10, order_id="o1"))
        log.record(_record(DecisionAction.BLOCKED_RISK, reason="max positions"))
        assert len(log.records) == 2
        assert log.records[0].action == DecisionAction.ENTERED
        assert log.records[1].action == DecisionAction.BLOCKED_RISK

    def test_to_dataframe_exposes_one_row_per_record(self):
        log = DecisionLog()
        log.record(_record(DecisionAction.ENTERED, quantity=10))
        log.record(_record(DecisionAction.EXIT, pnl=42.0))
        df = log.to_dataframe()
        assert len(df) == 2
        assert set(df.columns) >= {"symbol", "action", "quantity", "pnl"}

    def test_empty_log_returns_empty_dataframe(self):
        assert DecisionLog().to_dataframe().empty
