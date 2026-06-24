"""Tests for the TickAggregator — rolls ticks into fixed-interval OHLCV bars."""

from datetime import datetime

from app.core.constants import IST
from app.engine.live.aggregator import TickAggregator


def _t(h: int, m: int, s: int = 0) -> datetime:
    return datetime(2026, 6, 24, h, m, s, tzinfo=IST)


class TestBarFormation:
    def test_ticks_in_same_bucket_do_not_close_a_bar(self):
        agg = TickAggregator(interval_minutes=5)
        assert agg.add_tick("RELIANCE", 100.0, _t(9, 30, 1)) is None
        assert agg.add_tick("RELIANCE", 101.0, _t(9, 30, 30)) is None

    def test_tick_in_new_bucket_closes_prior_bar_and_returns_open_time(self):
        agg = TickAggregator(interval_minutes=5)
        agg.add_tick("RELIANCE", 100.0, _t(9, 30, 1))
        agg.add_tick("RELIANCE", 102.0, _t(9, 34, 59))
        closed = agg.add_tick("RELIANCE", 103.0, _t(9, 35, 1))
        assert closed == _t(9, 30, 0)

    def test_closed_bar_has_correct_ohlc(self):
        agg = TickAggregator(interval_minutes=5)
        agg.add_tick("RELIANCE", 100.0, _t(9, 30, 1))  # open
        agg.add_tick("RELIANCE", 105.0, _t(9, 31, 0))  # high
        agg.add_tick("RELIANCE", 98.0, _t(9, 32, 0))   # low
        agg.add_tick("RELIANCE", 101.0, _t(9, 34, 0))  # close
        agg.add_tick("RELIANCE", 110.0, _t(9, 35, 1))  # rolls bar
        df = agg.candles("RELIANCE")
        bar = df.iloc[-1]
        assert bar["open"] == 100.0
        assert bar["high"] == 105.0
        assert bar["low"] == 98.0
        assert bar["close"] == 101.0

    def test_bar_volume_is_delta_of_cumulative_day_volume(self):
        agg = TickAggregator(interval_minutes=5)
        agg.add_tick("RELIANCE", 100.0, _t(9, 30, 1), cumulative_volume=1000)
        agg.add_tick("RELIANCE", 101.0, _t(9, 34, 0), cumulative_volume=1500)
        agg.add_tick("RELIANCE", 102.0, _t(9, 35, 1), cumulative_volume=1600)
        df = agg.candles("RELIANCE")
        assert df.iloc[-1]["volume"] == 500  # 1500 - 1000 within the closed bar


class TestCandleWindow:
    def test_candles_returns_only_closed_bars_indexed_by_open_time(self):
        agg = TickAggregator(interval_minutes=5)
        agg.add_tick("RELIANCE", 100.0, _t(9, 30, 1))
        agg.add_tick("RELIANCE", 101.0, _t(9, 35, 1))  # closes 9:30 bar
        df = agg.candles("RELIANCE")
        assert len(df) == 1
        assert df.index[-1] == _t(9, 30, 0)
        assert set(df.columns) >= {"open", "high", "low", "close", "volume"}

    def test_window_is_trimmed_to_max_bars(self):
        agg = TickAggregator(interval_minutes=1, max_bars=3)
        for i in range(6):
            agg.add_tick("RELIANCE", 100.0 + i, _t(9, 30 + i, 1))
        df = agg.candles("RELIANCE")
        assert len(df) == 3

    def test_unknown_symbol_returns_empty_frame(self):
        agg = TickAggregator(interval_minutes=5)
        df = agg.candles("NOPE")
        assert df.empty

    def test_symbols_are_aggregated_independently(self):
        agg = TickAggregator(interval_minutes=5)
        agg.add_tick("RELIANCE", 100.0, _t(9, 30, 1))
        agg.add_tick("TCS", 200.0, _t(9, 30, 1))
        agg.add_tick("RELIANCE", 101.0, _t(9, 35, 1))
        agg.add_tick("TCS", 201.0, _t(9, 35, 1))
        assert agg.candles("RELIANCE").iloc[-1]["open"] == 100.0
        assert agg.candles("TCS").iloc[-1]["open"] == 200.0
