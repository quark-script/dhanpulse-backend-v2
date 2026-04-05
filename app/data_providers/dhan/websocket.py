"""Dhan WebSocket feed — real-time market data streaming.

Connection: wss://api-feed.dhan.co?version=2&token=xxx&clientId=xxx&authType=2

Key details:
- Requests are JSON, responses are binary (little-endian)
- Max 5 connections per user, 5000 instruments per connection
- Max 100 instruments per subscription message
- Server pings every 10s, closes if no pong within 40s
- Request codes: 15=subscribe ticker, 17=subscribe quote, 21=subscribe full
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import websockets
import websockets.asyncio.client

from app.core.constants import IST

if TYPE_CHECKING:
    from app.data_providers.dhan.security_map import SecurityMap

logger = logging.getLogger(__name__)

WS_URL = "wss://api-feed.dhan.co"


class RequestCode(IntEnum):
    CONNECT = 11
    DISCONNECT = 12
    SUBSCRIBE_TICKER = 15
    UNSUBSCRIBE_TICKER = 16
    SUBSCRIBE_QUOTE = 17
    UNSUBSCRIBE_QUOTE = 18
    SUBSCRIBE_FULL = 21
    UNSUBSCRIBE_FULL = 22


class ResponseCode(IntEnum):
    INDEX = 1
    TICKER = 2
    QUOTE = 4
    OI = 5
    PREV_CLOSE = 6
    MARKET_STATUS = 7
    FULL = 8
    DISCONNECT = 50


@dataclass
class TickData:
    """Parsed tick from WebSocket feed."""

    exchange_segment: str
    security_id: int
    ltp: float
    timestamp: datetime
    volume: int = 0
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    avg_price: float = 0.0
    oi: int = 0


# Callback type for tick handlers
TickHandler = Callable[[TickData], Any]

# Exchange segment code → name mapping
_EXCHANGE_SEGMENTS: dict[int, str] = {
    0: "IDX_I",
    1: "NSE_EQ",
    2: "NSE_FNO",
    3: "NSE_CURRENCY",
    4: "BSE_EQ",
    5: "MCX_COMM",
    6: "BSE_CURRENCY",
    7: "BSE_FNO",
}


def _parse_exchange_segment(code: int) -> str:
    return _EXCHANGE_SEGMENTS.get(code, f"UNKNOWN_{code}")


class DhanWebSocket:
    """Real-time market data feed via Dhan WebSocket API."""

    def __init__(
        self,
        access_token: str,
        client_id: str,
        *,
        on_tick: TickHandler | None = None,
        on_disconnect: Callable[[], Any] | None = None,
        max_reconnect_attempts: int = 5,
    ) -> None:
        self._access_token = access_token
        self._client_id = client_id
        self._on_tick = on_tick
        self._on_disconnect = on_disconnect
        self._max_reconnect_attempts = max_reconnect_attempts
        self._ws: Any = None
        self._running = False
        self._subscriptions: list[dict[str, str | int]] = []

    @property
    def ws_url(self) -> str:
        return (
            f"{WS_URL}?version=2"
            f"&token={self._access_token}"
            f"&clientId={self._client_id}"
            f"&authType=2"
        )

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._running

    async def connect(self) -> None:
        """Establish WebSocket connection and start listening."""
        self._running = True
        reconnect_count = 0

        while self._running and reconnect_count <= self._max_reconnect_attempts:
            try:
                async with websockets.asyncio.client.connect(
                    self.ws_url,
                    ping_interval=10,
                    ping_timeout=40,
                ) as ws:
                    self._ws = ws
                    reconnect_count = 0
                    logger.info("Dhan WebSocket connected")

                    # Re-subscribe if we had prior subscriptions
                    if self._subscriptions:
                        await self._send_subscribe(
                            RequestCode.SUBSCRIBE_QUOTE,
                            self._subscriptions,
                        )

                    await self._listen()

            except websockets.exceptions.ConnectionClosed as e:
                logger.warning("WebSocket closed: %s", e)
            except Exception:
                logger.exception("WebSocket error")

            self._ws = None
            if self._running:
                reconnect_count += 1
                wait = min(2 ** reconnect_count, 30)
                logger.info(
                    "Reconnecting in %ds (attempt %d/%d)",
                    wait, reconnect_count, self._max_reconnect_attempts,
                )
                await asyncio.sleep(wait)

        self._running = False
        if self._on_disconnect:
            self._on_disconnect()

    async def _listen(self) -> None:
        """Listen for binary messages from WebSocket."""
        async for message in self._ws:
            if isinstance(message, bytes):
                self._handle_binary(message)

    def _handle_binary(self, data: bytes) -> None:
        """Parse binary tick data (little-endian)."""
        if len(data) < 8:
            return

        try:
            # First byte is response type
            response_type = data[0]

            if response_type == ResponseCode.TICKER:
                tick = self._parse_ticker(data)
            elif response_type == ResponseCode.QUOTE:
                tick = self._parse_quote(data)
            elif response_type == ResponseCode.FULL:
                tick = self._parse_quote(data)  # Full includes quote data
            else:
                return

            if tick and self._on_tick:
                self._on_tick(tick)

        except Exception:
            logger.exception("Error parsing WebSocket message")

    def _parse_ticker(self, data: bytes) -> TickData | None:
        """Parse ticker mode response (LTP + timestamp)."""
        if len(data) < 17:
            return None

        # Byte layout (little-endian):
        # 0: response type, 1: exchange segment
        # 2-5: security ID (uint32), 6-9: LTP (float32)
        # 9-13: LTT timestamp (uint32)
        exchange_code = data[1]
        security_id = struct.unpack_from("<I", data, 2)[0]
        ltp = struct.unpack_from("<f", data, 6)[0]
        ltt = struct.unpack_from("<I", data, 10)[0]

        return TickData(
            exchange_segment=_parse_exchange_segment(exchange_code),
            security_id=security_id,
            ltp=round(ltp, 2),
            timestamp=datetime.fromtimestamp(ltt, tz=IST),
        )

    def _parse_quote(self, data: bytes) -> TickData | None:
        """Parse quote mode response (OHLCV + LTP)."""
        if len(data) < 41:
            return None

        exchange_code = data[1]
        security_id = struct.unpack_from("<I", data, 2)[0]
        ltp = struct.unpack_from("<f", data, 6)[0]
        ltt = struct.unpack_from("<I", data, 10)[0]

        # Additional quote fields after ticker data
        open_price = struct.unpack_from("<f", data, 14)[0]
        high_price = struct.unpack_from("<f", data, 18)[0]
        low_price = struct.unpack_from("<f", data, 22)[0]
        close_price = struct.unpack_from("<f", data, 26)[0]
        volume = struct.unpack_from("<I", data, 30)[0]
        avg_price = struct.unpack_from("<f", data, 34)[0]

        return TickData(
            exchange_segment=_parse_exchange_segment(exchange_code),
            security_id=security_id,
            ltp=round(ltp, 2),
            timestamp=datetime.fromtimestamp(ltt, tz=IST),
            open=round(open_price, 2),
            high=round(high_price, 2),
            low=round(low_price, 2),
            close=round(close_price, 2),
            volume=volume,
            avg_price=round(avg_price, 2),
        )

    async def subscribe(
        self,
        instruments: list[dict[str, str | int]],
        mode: RequestCode = RequestCode.SUBSCRIBE_QUOTE,
    ) -> None:
        """Subscribe to instruments.

        Args:
            instruments: [{"ExchangeSegment": "NSE_EQ", "SecurityId": "1333"}, ...]
            mode: SUBSCRIBE_TICKER (15), SUBSCRIBE_QUOTE (17), or SUBSCRIBE_FULL (21)
        """
        self._subscriptions = instruments
        if self._ws:
            await self._send_subscribe(mode, instruments)

    async def _send_subscribe(
        self,
        mode: RequestCode,
        instruments: list[dict[str, str | int]],
    ) -> None:
        """Send subscription message, chunked to 100 instruments max."""
        for i in range(0, len(instruments), 100):
            chunk = instruments[i : i + 100]
            msg = {
                "RequestCode": int(mode),
                "InstrumentCount": len(chunk),
                "InstrumentList": chunk,
            }
            await self._ws.send(json.dumps(msg))
            logger.info("Subscribed to %d instruments (mode=%s)", len(chunk), mode.name)

    async def unsubscribe(
        self,
        instruments: list[dict[str, str | int]],
        mode: RequestCode = RequestCode.UNSUBSCRIBE_QUOTE,
    ) -> None:
        """Unsubscribe from instruments."""
        if self._ws:
            for i in range(0, len(instruments), 100):
                chunk = instruments[i : i + 100]
                msg = {
                    "RequestCode": int(mode),
                    "InstrumentCount": len(chunk),
                    "InstrumentList": chunk,
                }
                await self._ws.send(json.dumps(msg))

    async def disconnect(self) -> None:
        """Gracefully disconnect."""
        self._running = False
        if self._ws:
            try:
                await self._ws.send(json.dumps({"RequestCode": 12}))
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    def build_instrument_list(
        self, symbols: list[str], security_map: SecurityMap | None = None
    ) -> list[dict[str, str | int]]:
        """Helper to build instrument list from symbols.

        Args:
            symbols: ["RELIANCE", "TCS", ...]
            security_map: SecurityMap instance (uses default if None)

        Returns:
            [{"ExchangeSegment": "NSE_EQ", "SecurityId": "2885"}, ...]
        """
        from app.data_providers.dhan.security_map import (
            get_default_security_map,
        )

        sec_map = security_map or get_default_security_map()
        instruments = []
        for symbol in symbols:
            info = sec_map.get(symbol)
            if info:
                instruments.append(
                    {
                        "ExchangeSegment": info.exchange_segment,
                        "SecurityId": info.security_id,
                    }
                )
            else:
                logger.warning("Unknown symbol for WebSocket: %s", symbol)
        return instruments
