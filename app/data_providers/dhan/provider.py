"""Dhan data provider — implements IDataProvider protocol.

Translates between DhanPulse domain models and Dhan REST API.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from app.core.constants import DHAN_MAX_HISTORY_DAYS, DHAN_RATE_LIMIT_PER_SEC, IST
from app.data_providers.dhan.client import DhanClient, DhanResponse
from app.data_providers.dhan.security_map import (
    SecurityInfo,
    SecurityMap,
    get_default_security_map,
)
from app.domain.candle import MarketDataResponse, OHLCVData

logger = logging.getLogger(__name__)


class DhanDataProvider:
    """IDataProvider implementation backed by Dhan REST API."""

    def __init__(
        self,
        client: DhanClient,
        security_map: SecurityMap | None = None,
    ) -> None:
        self._client = client
        self._security_map = security_map or get_default_security_map()

    @property
    def name(self) -> str:
        return "dhan"

    def get_rate_limit_ms(self) -> int:
        return int(1000 / DHAN_RATE_LIMIT_PER_SEC)

    def _to_ohlcv_list(self, resp: DhanResponse) -> list[OHLCVData]:
        """Convert DhanResponse arrays to list of OHLCVData."""
        candles: list[OHLCVData] = []
        n = len(resp.timestamp)
        for i in range(n):
            ts = datetime.fromtimestamp(resp.timestamp[i], tz=IST)
            candles.append(
                OHLCVData(
                    timestamp=ts,
                    open=resp.open[i],
                    high=resp.high[i],
                    low=resp.low[i],
                    close=resp.close[i],
                    # Dhan occasionally returns fractional volume — round it.
                    volume=round(resp.volume[i]),
                )
            )
        return candles

    async def fetch_ohlcv(
        self,
        symbol: str,
        interval: str,
        count: int,
    ) -> MarketDataResponse:
        """Fetch recent OHLCV candles for a symbol.

        Args:
            symbol: Trading symbol (e.g. "RELIANCE", "NIFTY")
            interval: Candle interval ("1", "5", "15", "25", "60", "D")
            count: Approximate number of candles to fetch

        Returns:
            MarketDataResponse with validated candles
        """
        info = self._security_map.get_or_raise(symbol)

        if interval == "D":
            return await self._fetch_daily(symbol, info, count)

        interval_minutes = int(interval)
        # Calculate how many days of history we need
        candles_per_day = (375 // interval_minutes)  # 375 min = 9:15-15:30
        days_needed = max(1, (count // candles_per_day) + 1)
        days_needed = min(days_needed, DHAN_MAX_HISTORY_DAYS)

        now = datetime.now(IST)
        from_date = now - timedelta(days=days_needed)

        resp = await self._client.fetch_intraday(
            security_id=info.security_id,
            exchange_segment=info.exchange_segment,
            instrument=info.instrument,
            interval=interval_minutes,
            from_date=from_date,
            to_date=now,
        )

        candles = self._to_ohlcv_list(resp)
        # Return the most recent `count` candles
        if len(candles) > count:
            candles = candles[-count:]

        return MarketDataResponse(
            symbol=symbol,
            security_id=info.security_id,
            interval=interval,
            candles=candles,
        )

    async def _fetch_daily(
        self,
        symbol: str,
        info: SecurityInfo | None = None,
        count: int = 365,
    ) -> MarketDataResponse:
        """Fetch daily candles."""
        sec_info = self._security_map.get_or_raise(symbol) if info is None else info

        now = datetime.now(IST)
        # Daily API supports up to 5 years
        days_needed = min(count, 365 * 5)
        from_date = now - timedelta(days=days_needed)

        resp = await self._client.fetch_historical(
            security_id=sec_info.security_id,
            exchange_segment=sec_info.exchange_segment,
            instrument=sec_info.instrument,
            from_date=from_date,
            to_date=now,
        )

        candles = self._to_ohlcv_list(resp)
        if len(candles) > count:
            candles = candles[-count:]

        return MarketDataResponse(
            symbol=symbol,
            security_id=sec_info.security_id,
            interval="D",
            candles=candles,
        )

    async def fetch_multiple_ohlcv(
        self,
        symbols: list[str],
        interval: str,
        count: int,
    ) -> list[MarketDataResponse]:
        """Fetch OHLCV for multiple symbols with rate limiting.

        Processes symbols sequentially to respect Dhan's 5 req/sec limit.
        """
        results: list[MarketDataResponse] = []
        for symbol in symbols:
            try:
                result = await self.fetch_ohlcv(symbol, interval, count)
                results.append(result)
            except Exception:
                logger.exception("Failed to fetch %s", symbol)
                # Return empty response for failed symbols
                results.append(
                    MarketDataResponse(
                        symbol=symbol,
                        interval=interval,
                        candles=[],
                    )
                )
        return results

    async def fetch_intraday_range(
        self,
        symbol: str,
        interval: int,
        from_date: datetime,
        to_date: datetime,
    ) -> MarketDataResponse:
        """Fetch intraday candles for a specific date range.

        Handles the 90-day API limit by chunking internally.
        """
        info = self._security_map.get_or_raise(symbol)
        all_candles: list[OHLCVData] = []

        current_start = from_date
        while current_start < to_date:
            chunk_end = min(
                current_start + timedelta(days=DHAN_MAX_HISTORY_DAYS),
                to_date,
            )
            resp = await self._client.fetch_intraday(
                security_id=info.security_id,
                exchange_segment=info.exchange_segment,
                instrument=info.instrument,
                interval=interval,
                from_date=current_start,
                to_date=chunk_end,
            )
            all_candles.extend(self._to_ohlcv_list(resp))
            current_start = chunk_end + timedelta(seconds=1)

        return MarketDataResponse(
            symbol=symbol,
            security_id=info.security_id,
            interval=str(interval),
            candles=all_candles,
        )

    async def fetch_daily_range(
        self,
        symbol: str,
        from_date: datetime,
        to_date: datetime,
    ) -> MarketDataResponse:
        """Fetch daily candles for a specific date range.

        Unlike the count-based daily path (which anchors to now), this
        honors an explicit window — Dhan serves daily history back to
        ~2014, which the regime calendar needs for pre-2021 India VIX.
        """
        info = self._security_map.get_or_raise(symbol)
        resp = await self._client.fetch_historical(
            security_id=info.security_id,
            exchange_segment=info.exchange_segment,
            instrument=info.instrument,
            from_date=from_date,
            to_date=to_date,
        )
        return MarketDataResponse(
            symbol=symbol,
            security_id=info.security_id,
            interval="D",
            candles=self._to_ohlcv_list(resp),
        )

    async def fetch_ltp(self, symbols: list[str]) -> dict[str, float]:
        """Fetch last traded prices for symbols.

        Returns: {symbol: ltp}
        """
        instrument_map = self._security_map.to_dhan_instrument_list(symbols)
        if not instrument_map:
            return {}

        data = await self._client.fetch_ltp(instrument_map)
        result: dict[str, float] = {}

        # Parse response: data is organized by exchange segment
        if isinstance(data, dict) and "data" in data:
            for _segment, instruments in data["data"].items():
                if isinstance(instruments, dict):
                    for sec_id_str, quote in instruments.items():
                        info = self._security_map.get_by_security_id(sec_id_str)
                        if info and isinstance(quote, dict):
                            ltp = quote.get("last_price", 0.0)
                            result[info.symbol] = float(ltp)

        return result

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()
