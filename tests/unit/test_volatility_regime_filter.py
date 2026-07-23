"""Tests for the volatility-gated mean-reversion score filter."""

from datetime import date, datetime

import pandas as pd

from app.backtesting.regime import MarketRegime
from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.engine.live.score_filter import VolatilityRegimeFilter


def _candles(atr_pct_target: float, n: int = 30) -> pd.DataFrame:
    # Build bars whose ATR(14) as %-of-close ~= atr_pct_target.
    close = 100.0
    rng = atr_pct_target / 100.0 * close  # per-bar high-low range
    ts = pd.date_range("2025-01-02 09:30", periods=n, freq="5min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": close,
            "high": close + rng / 2,
            "low": close - rng / 2,
            "close": close,
            "volume": 1000,
        }
    )


def _signal(strategy=StrategyId.MEAN_REVERSION, ts=datetime(2025, 1, 2, 9, 30)):
    return Signal(
        stock_id="TEST",
        symbol="TEST",
        direction=DirectionType.LONG,
        strategy_id=strategy,
        entry_price=100.0,
        stop_loss=99.0,
        target_price=102.0,
        timestamp=ts,
    )


_CAL = pd.Series(
    {date(2025, 1, 2): MarketRegime.VOLATILE, date(2025, 1, 3): MarketRegime.RANGE}
)


class TestVolatilityRegimeFilter:
    def test_accepts_pocket_signal(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(), _candles(0.5))
        assert res.accepted
        assert res.score is not None and res.score >= 0.30

    def test_rejects_non_volatile_regime(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(ts=datetime(2025, 1, 3, 9, 30)), _candles(0.5))
        assert not res.accepted
        assert res.reason == "regime not volatile"

    def test_rejects_date_absent_from_calendar(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(ts=datetime(2025, 6, 1, 9, 30)), _candles(0.5))
        assert not res.accepted
        assert res.reason == "regime not volatile"

    def test_rejects_low_atr(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(), _candles(0.1))
        assert not res.accepted
        assert res.reason == "atr_pct below floor"

    def test_rejects_non_mean_reversion_strategy(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(strategy=StrategyId.ORB), _candles(0.5))
        assert not res.accepted
        assert res.reason == "not target strategy"

    def test_falls_back_to_last_candle_when_timestamp_none(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        sig = _signal()
        sig.timestamp = None
        res = f.evaluate(sig, _candles(0.5))  # last candle date is 2025-01-02
        assert res.accepted

    def test_rejects_when_too_few_candles_for_atr(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(), _candles(0.5, n=3))
        assert not res.accepted
        assert res.reason == "insufficient candles for atr"

    def test_resolves_date_from_datetimeindex_when_no_timestamp_column(self):
        # The live loop's aggregated frame carries time as a DatetimeIndex with
        # no "timestamp" column, and generates signals with timestamp=None.
        candles = _candles(0.5).set_index("timestamp")
        assert "timestamp" not in candles.columns
        sig = _signal()
        sig.timestamp = None
        res = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30).evaluate(
            sig, candles
        )
        assert res.accepted  # last index date is 2025-01-02 (volatile)
