"""Tests for the shared research DB loaders (fake repositories, no database)."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from app.research import lab_data
from app.research.lab_data import load_index_daily_close

START = datetime(2026, 7, 1, tzinfo=UTC)
END = datetime(2026, 7, 31, tzinfo=UTC)


def _candle(ts: datetime, close: float) -> SimpleNamespace:
    return SimpleNamespace(
        timestamp=ts, open=close, high=close, low=close, close=close, volume=0
    )


class _Session:
    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False


@pytest.fixture
def fake_db(monkeypatch):
    """Swap the session + repositories; returns the dict the fakes read from."""
    db: dict = {"stocks": {}, "candles": [], "intervals": []}

    class _Stocks:
        def __init__(self, session: object) -> None:
            pass

        async def find_by_symbol(self, symbol: str):
            return db["stocks"].get(symbol)

    class _Candles:
        def __init__(self, session: object) -> None:
            pass

        async def find_by_range(self, *, stock_id, start, end, interval_minutes):
            db["intervals"].append(interval_minutes)
            return db["candles"]

    monkeypatch.setattr(lab_data, "_get_session_factory", lambda: _Session)
    monkeypatch.setattr(lab_data, "StockRepository", _Stocks)
    monkeypatch.setattr(lab_data, "CandleRepository", _Candles)
    return db


class TestLoadIndexDailyClose:
    async def test_closes_land_on_the_ist_trading_day(self, fake_db):
        # Daily candles are stored at IST midnight = 18:30 UTC the day before.
        fake_db["stocks"]["NIFTY"] = SimpleNamespace(id="n1")
        fake_db["candles"] = [
            _candle(datetime(2026, 7, 20, 18, 30, tzinfo=UTC), 25_000.0),
            _candle(datetime(2026, 7, 21, 18, 30, tzinfo=UTC), 25_100.0),
        ]

        closes = await load_index_daily_close("NIFTY", START, END)

        assert closes is not None
        assert closes.to_dict() == {
            pd.Timestamp("2026-07-21"): 25_000.0,
            pd.Timestamp("2026-07-22"): 25_100.0,
        }

    async def test_reads_daily_candles_not_intraday(self, fake_db):
        fake_db["stocks"]["NIFTY"] = SimpleNamespace(id="n1")
        fake_db["candles"] = [
            _candle(datetime(2026, 7, 20, 18, 30, tzinfo=UTC), 25_000.0)
        ]

        await load_index_daily_close("NIFTY", START, END)

        assert fake_db["intervals"] == [1440]

    async def test_unknown_symbol_returns_none(self, fake_db):
        assert await load_index_daily_close("NOPE", START, END) is None

    async def test_symbol_without_candles_returns_none(self, fake_db):
        fake_db["stocks"]["INDIA VIX"] = SimpleNamespace(id="v1")

        assert await load_index_daily_close("INDIA VIX", START, END) is None
