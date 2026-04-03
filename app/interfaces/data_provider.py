"""Data provider protocol — any market data source must implement this."""

from typing import Protocol

from app.domain.candle import MarketDataResponse


class IDataProvider(Protocol):
    @property
    def name(self) -> str: ...

    async def fetch_ohlcv(
        self, symbol: str, interval: str, count: int
    ) -> MarketDataResponse: ...

    async def fetch_multiple_ohlcv(
        self, symbols: list[str], interval: str, count: int
    ) -> list[MarketDataResponse]: ...

    def get_rate_limit_ms(self) -> int: ...
