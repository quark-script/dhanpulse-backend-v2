"""PaperTradingValidator forwards a score_filter into its ExecutionLoop."""

from app.backtesting.comparison import build_default_catalog
from app.engine.live.score_filter import PassThroughScoreFilter
from app.engine.live.validation import PaperTradingValidator


def test_validator_stores_score_filter():
    f = PassThroughScoreFilter()
    v = PaperTradingValidator(
        strategy_factory=lambda: build_default_catalog().get("mean_reversion"),
        score_filter=f,
    )
    assert v._score_filter is f


def test_validator_defaults_score_filter_to_none():
    v = PaperTradingValidator(
        strategy_factory=lambda: build_default_catalog().get("mean_reversion"),
    )
    assert v._score_filter is None
