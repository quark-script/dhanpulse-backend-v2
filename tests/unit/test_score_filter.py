"""Tests for the ScoreFilter seam — pluggable ML gate over rule-based signals."""

import pandas as pd

from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.engine.live.score_filter import PassThroughScoreFilter, ScoreResult


def _signal() -> Signal:
    return Signal(
        stock_id="1",
        symbol="RELIANCE",
        direction=DirectionType.LONG,
        strategy_id=StrategyId.ORB,
        entry_price=100.0,
    )


class TestPassThroughScoreFilter:
    def test_accepts_every_signal(self):
        result = PassThroughScoreFilter().evaluate(_signal(), pd.DataFrame())
        assert isinstance(result, ScoreResult)
        assert result.accepted is True

    def test_carries_no_score(self):
        result = PassThroughScoreFilter().evaluate(_signal(), pd.DataFrame())
        assert result.score is None
