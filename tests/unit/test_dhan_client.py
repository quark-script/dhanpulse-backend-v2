"""Tests for Dhan REST API client."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.data_providers.dhan.client import DhanAPIError, DhanClient, DhanResponse


@pytest.fixture
def client() -> DhanClient:
    return DhanClient(
        access_token="test-token",
        client_id="test-client-id",
        max_retries=2,
        timeout=5.0,
    )


class TestDhanClient:
    def test_headers(self, client: DhanClient) -> None:
        headers = client._headers
        assert headers["access-token"] == "test-token"
        assert headers["client-id"] == "test-client-id"
        assert headers["Content-Type"] == "application/json"

    def test_parse_chart_response(self, client: DhanClient) -> None:
        data = {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [1000, 2000],
            "timestamp": [1700000000, 1700000300],
        }
        resp = client._parse_chart_response(data)
        assert isinstance(resp, DhanResponse)
        assert len(resp.open) == 2
        assert resp.close == [101.0, 102.0]
        assert resp.volume == [1000, 2000]

    def test_parse_empty_response(self, client: DhanClient) -> None:
        resp = client._parse_chart_response({})
        assert resp.open == []
        assert resp.timestamp == []

    @pytest.mark.asyncio
    async def test_fetch_intraday_calls_post(self, client: DhanClient) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [5000],
            "timestamp": [1700000000],
        }

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response
        mock_client.is_closed = False
        client._client = mock_client

        result = await client.fetch_intraday(
            security_id="2885",
            exchange_segment="NSE_EQ",
            instrument="EQUITY",
            interval=5,
            from_date=datetime(2026, 1, 1, 9, 15),
            to_date=datetime(2026, 1, 1, 15, 30),
        )

        assert len(result.open) == 1
        assert result.close == [100.5]
        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert call_args[0][0] == "/charts/intraday"
        body = call_args[1]["json"]
        assert body["securityId"] == "2885"
        assert body["interval"] == "5"

    @pytest.mark.asyncio
    async def test_fetch_historical_calls_post(self, client: DhanClient) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "open": [2500.0],
            "high": [2550.0],
            "low": [2480.0],
            "close": [2530.0],
            "volume": [100000],
            "timestamp": [1700000000],
        }

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response
        mock_client.is_closed = False
        client._client = mock_client

        result = await client.fetch_historical(
            security_id="2885",
            exchange_segment="NSE_EQ",
            instrument="EQUITY",
            from_date=datetime(2025, 1, 1),
            to_date=datetime(2025, 6, 30),
        )

        assert len(result.close) == 1
        body = mock_client.post.call_args[1]["json"]
        assert body["fromDate"] == "2025-01-01"

    @pytest.mark.asyncio
    async def test_api_error_raises(self, client: DhanClient) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Bad Request"
        mock_response.json.side_effect = Exception("not json")

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response
        mock_client.is_closed = False
        client._client = mock_client

        with pytest.raises(DhanAPIError) as exc_info:
            await client.fetch_intraday(
                "2885",
                "NSE_EQ",
                "EQUITY",
                5,
                datetime(2026, 1, 1),
                datetime(2026, 1, 2),
            )
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_retry_on_rate_limit(self, client: DhanClient) -> None:
        rate_limited = MagicMock()
        rate_limited.status_code = 429

        success = MagicMock()
        success.status_code = 200
        success.json.return_value = {
            "open": [],
            "high": [],
            "low": [],
            "close": [],
            "volume": [],
            "timestamp": [],
        }

        mock_client = AsyncMock()
        mock_client.post.side_effect = [rate_limited, success]
        mock_client.is_closed = False
        client._client = mock_client

        result = await client.fetch_intraday(
            "2885",
            "NSE_EQ",
            "EQUITY",
            5,
            datetime(2026, 1, 1),
            datetime(2026, 1, 2),
        )
        assert result.open == []
        assert mock_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_fetch_ltp(self, client: DhanClient) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": {"NSE_EQ": {"2885": {"last_price": 2500.0}}}
        }

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response
        mock_client.is_closed = False
        client._client = mock_client

        result = await client.fetch_ltp({"NSE_EQ": [2885]})
        assert result["data"]["NSE_EQ"]["2885"]["last_price"] == 2500.0

    @pytest.mark.asyncio
    async def test_close(self, client: DhanClient) -> None:
        mock_client = AsyncMock()
        mock_client.is_closed = False
        client._client = mock_client

        await client.close()
        mock_client.aclose.assert_called_once()
