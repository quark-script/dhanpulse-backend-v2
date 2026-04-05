"""Dhan REST API client — async httpx wrapper for market data endpoints.

Handles:
- Intraday charts (POST /v2/charts/intraday) — max 90 days per request
- Historical daily charts (POST /v2/charts/historical)
- Market quotes (POST /v2/marketfeed/ltp, /ohlc, /quote)
- Rate limiting (5 req/sec for data APIs)
- Retry with exponential backoff
- Error mapping to AppException
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

from app.core.constants import DHAN_RATE_LIMIT_PER_SEC

logger = logging.getLogger(__name__)

BASE_URL = "https://api.dhan.co/v2"


@dataclass
class DhanResponse:
    """Parsed response from Dhan API."""

    open: list[float] = field(default_factory=list)
    high: list[float] = field(default_factory=list)
    low: list[float] = field(default_factory=list)
    close: list[float] = field(default_factory=list)
    volume: list[int] = field(default_factory=list)
    timestamp: list[int] = field(default_factory=list)


class DhanAPIError(Exception):
    """Raised when Dhan API returns an error."""

    def __init__(self, status_code: int, message: str, details: Any = None) -> None:
        self.status_code = status_code
        self.message = message
        self.details = details
        super().__init__(f"Dhan API error {status_code}: {message}")


class DhanClient:
    """Async HTTP client for Dhan REST API."""

    def __init__(
        self,
        access_token: str,
        client_id: str,
        *,
        max_retries: int = 3,
        timeout: float = 30.0,
    ) -> None:
        self._access_token = access_token
        self._client_id = client_id
        self._max_retries = max_retries
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        # Simple rate limiter: track timestamps of recent requests
        self._request_times: list[float] = []
        self._rate_limit = DHAN_RATE_LIMIT_PER_SEC

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "access-token": self._access_token,
            "client-id": self._client_id,
        }

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=BASE_URL,
                headers=self._headers,
                timeout=self._timeout,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def _rate_limit_wait(self) -> None:
        """Enforce rate limit of N requests per second."""
        now = time.monotonic()
        # Remove timestamps older than 1 second
        self._request_times = [
            t for t in self._request_times if now - t < 1.0
        ]
        if len(self._request_times) >= self._rate_limit:
            sleep_time = 1.0 - (now - self._request_times[0])
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
        self._request_times.append(time.monotonic())

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST with rate limiting and retry."""
        client = await self._get_client()
        last_error: Exception | None = None

        for attempt in range(self._max_retries):
            await self._rate_limit_wait()
            try:
                response = await client.post(path, json=body)

                if response.status_code == 429:
                    # Rate limited — back off
                    wait = 2 ** attempt
                    logger.warning(
                        "Dhan rate limited, retrying in %ds (attempt %d/%d)",
                        wait, attempt + 1, self._max_retries,
                    )
                    await asyncio.sleep(wait)
                    continue

                if response.status_code >= 400:
                    error_body: Any = response.text
                    with contextlib.suppress(Exception):
                        error_body = response.json()
                    raise DhanAPIError(
                        response.status_code,
                        f"API error on {path}",
                        details=error_body,
                    )

                return response.json()  # type: ignore[no-any-return]

            except httpx.TimeoutException as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(
                    "Dhan request timeout, retrying in %ds (attempt %d/%d)",
                    wait, attempt + 1, self._max_retries,
                )
                await asyncio.sleep(wait)
            except httpx.HTTPError as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(
                    "Dhan HTTP error: %s, retrying in %ds (attempt %d/%d)",
                    str(e), wait, attempt + 1, self._max_retries,
                )
                await asyncio.sleep(wait)

        raise DhanAPIError(
            0,
            f"Failed after {self._max_retries} retries on {path}",
            details=str(last_error),
        )

    def _parse_chart_response(self, data: dict[str, Any]) -> DhanResponse:
        """Parse chart API response arrays into DhanResponse."""
        return DhanResponse(
            open=data.get("open", []),
            high=data.get("high", []),
            low=data.get("low", []),
            close=data.get("close", []),
            volume=data.get("volume", []),
            timestamp=data.get("timestamp", []),
        )

    async def fetch_intraday(
        self,
        security_id: str,
        exchange_segment: str,
        instrument: str,
        interval: int,
        from_date: datetime,
        to_date: datetime,
    ) -> DhanResponse:
        """Fetch intraday OHLCV candles.

        Args:
            security_id: Dhan security ID
            exchange_segment: e.g. "NSE_EQ", "IDX_I"
            instrument: e.g. "EQUITY", "INDEX"
            interval: candle interval in minutes (1, 5, 15, 25, 60)
            from_date: start datetime
            to_date: end datetime

        Returns:
            DhanResponse with OHLCV arrays
        """
        body = {
            "securityId": security_id,
            "exchangeSegment": exchange_segment,
            "instrument": instrument,
            "interval": str(interval),
            "fromDate": from_date.strftime("%Y-%m-%d %H:%M:%S"),
            "toDate": to_date.strftime("%Y-%m-%d %H:%M:%S"),
        }
        data = await self._post("/charts/intraday", body)
        return self._parse_chart_response(data)

    async def fetch_historical(
        self,
        security_id: str,
        exchange_segment: str,
        instrument: str,
        from_date: datetime,
        to_date: datetime,
        *,
        expiry_code: int = 0,
    ) -> DhanResponse:
        """Fetch daily historical OHLCV candles.

        Args:
            security_id: Dhan security ID
            exchange_segment: e.g. "NSE_EQ"
            instrument: e.g. "EQUITY"
            from_date: start date
            to_date: end date
            expiry_code: 0=near, 1=next, 2=far (for F&O)

        Returns:
            DhanResponse with OHLCV arrays
        """
        body = {
            "securityId": security_id,
            "exchangeSegment": exchange_segment,
            "instrument": instrument,
            "fromDate": from_date.strftime("%Y-%m-%d"),
            "toDate": to_date.strftime("%Y-%m-%d"),
            "expiryCode": expiry_code,
        }
        data = await self._post("/charts/historical", body)
        return self._parse_chart_response(data)

    async def fetch_ltp(
        self, instruments: dict[str, list[int]]
    ) -> dict[str, Any]:
        """Fetch last traded price for instruments.

        Args:
            instruments: {exchange_segment: [security_id, ...]}
                         e.g. {"NSE_EQ": [11536, 1333]}

        Returns:
            Raw API response with LTP data
        """
        return await self._post("/marketfeed/ltp", instruments)

    async def fetch_ohlc(
        self, instruments: dict[str, list[int]]
    ) -> dict[str, Any]:
        """Fetch OHLC quotes for instruments.

        Args:
            instruments: {exchange_segment: [security_id, ...]}

        Returns:
            Raw API response with OHLC data
        """
        return await self._post("/marketfeed/ohlc", instruments)

    async def fetch_quote(
        self, instruments: dict[str, list[int]]
    ) -> dict[str, Any]:
        """Fetch full market depth quote for instruments.

        Args:
            instruments: {exchange_segment: [security_id, ...]}

        Returns:
            Raw API response with full quote data including market depth
        """
        return await self._post("/marketfeed/quote", instruments)
