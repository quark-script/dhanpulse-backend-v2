"""Tests for Dhan data provider."""

from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from app.core.constants import IST
from app.data_providers.dhan.client import DhanClient, DhanResponse
from app.data_providers.dhan.provider import DhanDataProvider


def _mock_client() -> DhanClient:
    client = AsyncMock(spec=DhanClient)
    return client


def _make_dhan_response(n: int = 5) -> DhanResponse:
    """Create a mock DhanResponse with n candles."""
    base_ts = int(datetime(2026, 4, 2, 9, 15, tzinfo=IST).timestamp())
    return DhanResponse(
        open=[100.0 + i for i in range(n)],
        high=[101.0 + i for i in range(n)],
        low=[99.0 + i for i in range(n)],
        close=[100.5 + i for i in range(n)],
        volume=[1000 * (i + 1) for i in range(n)],
        timestamp=[base_ts + 300 * i for i in range(n)],
    )


class TestDhanDataProvider:
    def test_name(self) -> None:
        provider = DhanDataProvider(client=_mock_client())
        assert provider.name == "dhan"

    def test_rate_limit(self) -> None:
        provider = DhanDataProvider(client=_mock_client())
        assert provider.get_rate_limit_ms() == 200  # 1000/5

    @pytest.mark.asyncio
    async def test_fetch_ohlcv(self) -> None:
        client = _mock_client()
        client.fetch_intraday.return_value = _make_dhan_response(10)
        provider = DhanDataProvider(client=client)

        result = await provider.fetch_ohlcv("RELIANCE", "5", 10)

        assert result.symbol == "RELIANCE"
        assert result.interval == "5"
        assert result.security_id == "2885"
        assert len(result.candles) == 10
        client.fetch_intraday.assert_called_once()

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_trims_to_count(self) -> None:
        client = _mock_client()
        client.fetch_intraday.return_value = _make_dhan_response(20)
        provider = DhanDataProvider(client=client)

        result = await provider.fetch_ohlcv("RELIANCE", "5", 5)
        assert len(result.candles) == 5

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_daily(self) -> None:
        client = _mock_client()
        client.fetch_historical.return_value = _make_dhan_response(30)
        provider = DhanDataProvider(client=client)

        result = await provider.fetch_ohlcv("RELIANCE", "D", 30)

        assert result.interval == "D"
        assert len(result.candles) == 30
        client.fetch_historical.assert_called_once()

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_unknown_symbol(self) -> None:
        client = _mock_client()
        provider = DhanDataProvider(client=client)

        with pytest.raises(KeyError, match="Unknown symbol"):
            await provider.fetch_ohlcv("NONEXISTENT", "5", 10)

    @pytest.mark.asyncio
    async def test_fetch_multiple_ohlcv(self) -> None:
        client = _mock_client()
        client.fetch_intraday.return_value = _make_dhan_response(5)
        provider = DhanDataProvider(client=client)

        results = await provider.fetch_multiple_ohlcv(
            ["RELIANCE", "TCS"], "5", 5
        )

        assert len(results) == 2
        assert results[0].symbol == "RELIANCE"
        assert results[1].symbol == "TCS"

    @pytest.mark.asyncio
    async def test_fetch_multiple_handles_errors(self) -> None:
        client = _mock_client()
        client.fetch_intraday.side_effect = [
            _make_dhan_response(5),
            Exception("API error"),
        ]
        provider = DhanDataProvider(client=client)

        results = await provider.fetch_multiple_ohlcv(
            ["RELIANCE", "TCS"], "5", 5
        )

        assert len(results) == 2
        assert len(results[0].candles) == 5
        assert len(results[1].candles) == 0  # Failed, empty

    @pytest.mark.asyncio
    async def test_to_ohlcv_list_converts_timestamps(self) -> None:
        client = _mock_client()
        provider = DhanDataProvider(client=client)

        resp = _make_dhan_response(2)
        candles = provider._to_ohlcv_list(resp)

        assert len(candles) == 2
        assert candles[0].timestamp.tzinfo is not None  # Has timezone
        assert candles[0].open == 100.0
        assert candles[0].volume == 1000

    @pytest.mark.asyncio
    async def test_to_ohlcv_list_rounds_fractional_volume(self) -> None:
        # Dhan occasionally returns fractional volume (seen live: 246460.5
        # for TRENT) — must round to int, not blow up OHLCVData validation.
        client = _mock_client()
        provider = DhanDataProvider(client=client)

        resp = _make_dhan_response(1)
        resp.volume = [246460.5]
        candles = provider._to_ohlcv_list(resp)

        assert candles[0].volume == 246460

    @pytest.mark.asyncio
    async def test_fetch_daily_range(self) -> None:
        # Explicit-window daily fetch (regime calendar needs VIX daily back
        # to 2017; the count-based _fetch_daily anchors to now and can't
        # reach it).
        client = _mock_client()
        client.fetch_historical.return_value = _make_dhan_response(3)
        provider = DhanDataProvider(client=client)

        result = await provider.fetch_daily_range(
            "INDIA VIX",
            from_date=datetime(2017, 1, 1, tzinfo=IST),
            to_date=datetime(2021, 8, 4, tzinfo=IST),
        )

        assert result.symbol == "INDIA VIX"
        assert result.interval == "D"
        assert len(result.candles) == 3
        call = client.fetch_historical.call_args
        assert call.kwargs["from_date"] == datetime(2017, 1, 1, tzinfo=IST)
        assert call.kwargs["to_date"] == datetime(2021, 8, 4, tzinfo=IST)

    @pytest.mark.asyncio
    async def test_fetch_intraday_range(self) -> None:
        client = _mock_client()
        client.fetch_intraday.return_value = _make_dhan_response(10)
        provider = DhanDataProvider(client=client)

        result = await provider.fetch_intraday_range(
            "RELIANCE",
            interval=5,
            from_date=datetime(2026, 1, 1, 9, 15, tzinfo=IST),
            to_date=datetime(2026, 1, 15, 15, 30, tzinfo=IST),
        )

        assert result.symbol == "RELIANCE"
        assert len(result.candles) == 10

    @pytest.mark.asyncio
    async def test_fetch_intraday_range_chunks(self) -> None:
        """Date range > 90 days should result in multiple API calls."""
        client = _mock_client()
        client.fetch_intraday.return_value = _make_dhan_response(5)
        provider = DhanDataProvider(client=client)

        result = await provider.fetch_intraday_range(
            "RELIANCE",
            interval=5,
            from_date=datetime(2025, 1, 1, 9, 15, tzinfo=IST),
            to_date=datetime(2025, 7, 1, 15, 30, tzinfo=IST),
        )

        # 181 days / 90 days = 3 chunks (90+90+1)
        assert client.fetch_intraday.call_count == 3
        assert len(result.candles) == 15  # 5 per chunk

    @pytest.mark.asyncio
    async def test_fetch_ltp(self) -> None:
        client = _mock_client()
        client.fetch_ltp.return_value = {
            "data": {
                "NSE_EQ": {
                    "2885": {"last_price": 2500.0},
                }
            }
        }
        provider = DhanDataProvider(client=client)

        result = await provider.fetch_ltp(["RELIANCE"])
        assert result.get("RELIANCE") == 2500.0

    @pytest.mark.asyncio
    async def test_close(self) -> None:
        client = _mock_client()
        provider = DhanDataProvider(client=client)
        await provider.close()
        client.close.assert_called_once()
