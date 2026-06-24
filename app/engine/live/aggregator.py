"""Tick aggregation — rolls real-time ticks into fixed-interval OHLCV bars.

The live execution loop consumes ticks one at a time but strategies operate on
candle DataFrames. ``TickAggregator`` buckets ticks by interval (timestamp
floored to ``interval_minutes``), accumulates OHLC from tick prices and bar
volume from the cumulative day-volume delta, and emits a closed bar when a tick
rolls into a new bucket.

Pure and synchronous — no I/O, no event loop. One aggregator instance tracks
many symbols independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from datetime import datetime

_COLUMNS = ["open", "high", "low", "close", "volume"]


@dataclass
class _Bar:
    open_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


class TickAggregator:
    """Accumulates ticks into rolling per-symbol OHLCV bars."""

    def __init__(self, interval_minutes: int = 5, max_bars: int = 120) -> None:
        self._interval_minutes = interval_minutes
        self._max_bars = max_bars
        self._current: dict[str, _Bar] = {}
        self._closed: dict[str, list[_Bar]] = {}
        # cumulative day-volume at the start of the current bar, per symbol
        self._bar_start_cum: dict[str, int] = {}
        self._last_cum: dict[str, int] = {}

    def add_tick(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
        cumulative_volume: int = 0,
    ) -> datetime | None:
        """Add a tick; return the open-time of a bar that just closed, else None."""
        bucket = self._bucket(timestamp)
        self._last_cum[symbol] = cumulative_volume
        current = self._current.get(symbol)

        if current is None:
            self._start_bar(symbol, bucket, price, cumulative_volume)
            return None

        if bucket == current.open_time:
            current.high = max(current.high, price)
            current.low = min(current.low, price)
            current.close = price
            current.volume = cumulative_volume - self._bar_start_cum[symbol]
            return None

        # New bucket → finalize the current bar and start a fresh one.
        closed_time = current.open_time
        self._closed.setdefault(symbol, []).append(current)
        self._trim(symbol)
        self._start_bar(symbol, bucket, price, cumulative_volume)
        return closed_time

    def candles(self, symbol: str) -> pd.DataFrame:
        """Rolling window of closed bars, indexed by bar open time."""
        bars = self._closed.get(symbol, [])
        if not bars:
            return pd.DataFrame(columns=_COLUMNS)
        df = pd.DataFrame(
            [[b.open, b.high, b.low, b.close, b.volume] for b in bars],
            columns=_COLUMNS,
            index=pd.DatetimeIndex([b.open_time for b in bars]),
        )
        return df

    # ── internals ──────────────────────────────────────────────────────

    def _start_bar(
        self, symbol: str, bucket: datetime, price: float, cum: int
    ) -> None:
        self._current[symbol] = _Bar(bucket, price, price, price, price, 0)
        self._bar_start_cum[symbol] = cum

    def _bucket(self, ts: datetime) -> datetime:
        floored_minute = (ts.minute // self._interval_minutes) * self._interval_minutes
        return ts.replace(minute=floored_minute, second=0, microsecond=0)

    def _trim(self, symbol: str) -> None:
        bars = self._closed[symbol]
        if len(bars) > self._max_bars:
            del bars[: len(bars) - self._max_bars]
