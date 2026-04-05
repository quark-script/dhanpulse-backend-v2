"""Market data service — fetch, validate, and store candles.

Orchestrates:
1. Fetch candles from data provider (Dhan API)
2. Validate OHLCV data
3. Store to database via CandleRepository
"""

from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.data_providers.dhan.provider import DhanDataProvider
from app.db.repositories.candle import CandleRepository
from app.db.repositories.stock import StockRepository
from app.domain.candle import MarketDataResponse, OHLCVData
from app.utils.candle_validator import validate_candles

logger = logging.getLogger(__name__)


class MarketDataService:
    """Fetch, validate, and store market data."""

    def __init__(
        self,
        provider: DhanDataProvider,
        session: AsyncSession,
    ) -> None:
        self._provider = provider
        self._candle_repo = CandleRepository(session)
        self._stock_repo = StockRepository(session)

    async def fetch_and_store(
        self,
        interval: str = "5",
        count: int = 50,
    ) -> dict[str, int]:
        """Fetch latest candles for all active stocks and store them.

        Returns:
            {"fetched": N, "stored": M, "errors": E, "invalid": I}
        """
        stocks = await self._stock_repo.find_active()
        symbols = [
            s.symbol for s in stocks
            if s.dhan_security_id or s.symbol  # Has a Dhan mapping
        ]

        fetched_total = 0
        stored_total = 0
        error_count = 0
        invalid_count = 0

        for symbol in symbols:
            try:
                response = await self._provider.fetch_ohlcv(
                    symbol, interval, count
                )
                fetched_total += len(response.candles)

                # Validate candles
                valid, errors = validate_candles(response.candles)
                if errors:
                    invalid_count += len(errors)
                    logger.warning(
                        "Validation errors for %s: %s",
                        symbol, errors[:3],
                    )

                if not valid:
                    continue

                # Find stock to get its DB ID
                stock = await self._stock_repo.find_by_symbol(symbol)
                if stock is None:
                    logger.warning("Stock not in DB: %s", symbol)
                    continue

                # Prepare candle dicts for upsert
                candle_dicts = [
                    {
                        "stock_id": stock.id,
                        "timestamp": c.timestamp,
                        "open": c.open,
                        "high": c.high,
                        "low": c.low,
                        "close": c.close,
                        "volume": c.volume,
                        "provider": "DHAN",
                        "interval_minutes": int(interval),
                    }
                    for c in valid
                ]
                stored = await self._candle_repo.bulk_upsert(candle_dicts)
                stored_total += stored

            except Exception:
                error_count += 1
                logger.exception("Failed to fetch/store %s", symbol)

        summary = {
            "fetched": fetched_total,
            "stored": stored_total,
            "errors": error_count,
            "invalid": invalid_count,
        }
        logger.info("Market data sync: %s", summary)
        return summary

    async def fetch_and_store_symbol(
        self,
        symbol: str,
        interval: str = "5",
        count: int = 50,
    ) -> int:
        """Fetch and store candles for a single symbol.

        Returns:
            Number of candles stored
        """
        response = await self._provider.fetch_ohlcv(symbol, interval, count)

        valid, errors = validate_candles(response.candles)
        if errors:
            logger.warning(
                "Validation errors for %s: %s", symbol, errors[:3]
            )

        if not valid:
            return 0

        stock = await self._stock_repo.find_by_symbol(symbol)
        if stock is None:
            raise ValueError(f"Stock not in DB: {symbol}")

        candle_dicts = [
            {
                "stock_id": stock.id,
                "timestamp": c.timestamp,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
                "provider": "DHAN",
                "interval_minutes": int(interval),
            }
            for c in valid
        ]
        return await self._candle_repo.bulk_upsert(candle_dicts)

    async def get_latest_candles(
        self,
        symbol: str,
        count: int = 50,
        interval: str = "5",
    ) -> MarketDataResponse:
        """Fetch latest candles directly from provider (no DB storage)."""
        return await self._provider.fetch_ohlcv(symbol, interval, count)

    async def get_candles_from_db(
        self,
        stock_id: str,
        count: int = 50,
        interval_minutes: int = 5,
    ) -> list[OHLCVData]:
        """Get candles from database."""
        models = await self._candle_repo.find_recent(
            stock_id, count, interval_minutes
        )
        return [
            OHLCVData(
                timestamp=m.timestamp,
                open=m.open,
                high=m.high,
                low=m.low,
                close=m.close,
                volume=m.volume,
            )
            for m in models
        ]

    async def get_candles_by_range(
        self,
        stock_id: str,
        start: datetime,
        end: datetime,
        interval_minutes: int = 5,
    ) -> list[OHLCVData]:
        """Get candles from database for a date range."""
        models = await self._candle_repo.find_by_range(
            stock_id, start, end, interval_minutes
        )
        return [
            OHLCVData(
                timestamp=m.timestamp,
                open=m.open,
                high=m.high,
                low=m.low,
                close=m.close,
                volume=m.volume,
            )
            for m in models
        ]
