"""Historical data backfill service.

Handles the 90-day Dhan API limit for intraday data by chunking requests.
Supports backfilling multiple stocks with progress tracking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import DHAN_MAX_HISTORY_DAYS, IST
from app.data_providers.dhan.provider import DhanDataProvider
from app.db.repositories.candle import CandleRepository
from app.db.repositories.stock import StockRepository
from app.utils.candle_validator import validate_candles

logger = logging.getLogger(__name__)


@dataclass
class BackfillProgress:
    """Progress tracker for a backfill operation."""

    symbol: str
    total_chunks: int = 0
    completed_chunks: int = 0
    candles_fetched: int = 0
    candles_stored: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return self.completed_chunks >= self.total_chunks

    @property
    def pct_complete(self) -> float:
        if self.total_chunks == 0:
            return 100.0
        return (self.completed_chunks / self.total_chunks) * 100


@dataclass
class BackfillResult:
    """Summary of a full backfill operation."""

    symbols_requested: int = 0
    symbols_completed: int = 0
    total_candles_fetched: int = 0
    total_candles_stored: int = 0
    errors: list[str] = field(default_factory=list)
    progress: dict[str, BackfillProgress] = field(default_factory=dict)


class BackfillService:
    """Backfill historical candle data from Dhan API."""

    def __init__(
        self,
        provider: DhanDataProvider,
        session: AsyncSession,
    ) -> None:
        self._provider = provider
        self._candle_repo = CandleRepository(session)
        self._stock_repo = StockRepository(session)

    def _compute_chunks(
        self,
        from_date: datetime,
        to_date: datetime,
        chunk_days: int = DHAN_MAX_HISTORY_DAYS,
    ) -> list[tuple[datetime, datetime]]:
        """Split a date range into chunks of max `chunk_days`."""
        chunks = []
        current = from_date
        while current < to_date:
            chunk_end = min(current + timedelta(days=chunk_days), to_date)
            chunks.append((current, chunk_end))
            current = chunk_end + timedelta(seconds=1)
        return chunks

    async def backfill_symbol(
        self,
        symbol: str,
        from_date: datetime,
        to_date: datetime | None = None,
        interval: int = 5,
    ) -> BackfillProgress:
        """Backfill intraday candles for a single symbol.

        Args:
            symbol: Trading symbol (e.g. "RELIANCE")
            from_date: Start date for backfill
            to_date: End date (defaults to now)
            interval: Candle interval in minutes

        Returns:
            BackfillProgress with stats
        """
        to_date = to_date or datetime.now(IST)
        chunks = self._compute_chunks(from_date, to_date)

        progress = BackfillProgress(
            symbol=symbol,
            total_chunks=len(chunks),
        )

        stock = await self._stock_repo.find_by_symbol(symbol)
        if stock is None:
            progress.errors.append(f"Stock not in DB: {symbol}")
            return progress

        for chunk_start, chunk_end in chunks:
            try:
                response = await self._provider.fetch_intraday_range(
                    symbol=symbol,
                    interval=interval,
                    from_date=chunk_start,
                    to_date=chunk_end,
                )

                valid, errors = validate_candles(response.candles)
                if errors:
                    progress.errors.extend(errors[:5])

                progress.candles_fetched += len(response.candles)

                if valid:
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
                            "interval_minutes": interval,
                        }
                        for c in valid
                    ]
                    stored = await self._candle_repo.bulk_upsert(candle_dicts)
                    progress.candles_stored += stored

                progress.completed_chunks += 1
                logger.info(
                    "Backfill %s: chunk %d/%d done (%d candles)",
                    symbol,
                    progress.completed_chunks,
                    progress.total_chunks,
                    len(valid),
                )

            except Exception as e:
                progress.completed_chunks += 1
                progress.errors.append(
                    f"Chunk {chunk_start.date()}-{chunk_end.date()}: {e}"
                )
                logger.exception(
                    "Backfill error for %s chunk %s-%s",
                    symbol, chunk_start.date(), chunk_end.date(),
                )

        return progress

    async def backfill_daily(
        self,
        symbol: str,
        from_date: datetime,
        to_date: datetime | None = None,
    ) -> BackfillProgress:
        """Backfill daily candles for a symbol.

        Daily API supports up to 5 years, no chunking needed for most cases.
        """
        to_date = to_date or datetime.now(IST)
        progress = BackfillProgress(symbol=symbol, total_chunks=1)

        stock = await self._stock_repo.find_by_symbol(symbol)
        if stock is None:
            progress.errors.append(f"Stock not in DB: {symbol}")
            return progress

        try:
            days_needed = (to_date - from_date).days
            response = await self._provider.fetch_ohlcv(
                symbol, "D", count=days_needed
            )

            valid, errors = validate_candles(response.candles)
            if errors:
                progress.errors.extend(errors[:5])

            progress.candles_fetched = len(response.candles)

            if valid:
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
                        "interval_minutes": 1440,  # daily
                    }
                    for c in valid
                ]
                progress.candles_stored = await self._candle_repo.bulk_upsert(
                    candle_dicts
                )

            progress.completed_chunks = 1

        except Exception as e:
            progress.completed_chunks = 1
            progress.errors.append(str(e))
            logger.exception("Backfill daily error for %s", symbol)

        return progress

    async def backfill_all_nifty50(
        self,
        from_date: datetime,
        to_date: datetime | None = None,
        interval: int = 5,
    ) -> BackfillResult:
        """Backfill all NIFTY 50 stocks.

        Args:
            from_date: Start date
            to_date: End date (defaults to now)
            interval: Candle interval in minutes

        Returns:
            BackfillResult with aggregate stats
        """
        from app.data_providers.dhan.security_map import NIFTY_50_STOCKS

        to_date = to_date or datetime.now(IST)
        symbols = list(NIFTY_50_STOCKS.keys())
        result = BackfillResult(symbols_requested=len(symbols))

        for symbol in symbols:
            progress = await self.backfill_symbol(
                symbol, from_date, to_date, interval
            )
            result.progress[symbol] = progress
            result.total_candles_fetched += progress.candles_fetched
            result.total_candles_stored += progress.candles_stored

            if progress.errors:
                result.errors.extend(
                    [f"{symbol}: {e}" for e in progress.errors[:3]]
                )

            if progress.is_complete:
                result.symbols_completed += 1

            logger.info(
                "Backfill progress: %d/%d symbols done",
                result.symbols_completed,
                result.symbols_requested,
            )

        return result

    async def backfill_indices(
        self,
        from_date: datetime,
        to_date: datetime | None = None,
        interval: int = 5,
    ) -> BackfillResult:
        """Backfill NIFTY 50, Bank NIFTY, and India VIX."""
        to_date = to_date or datetime.now(IST)
        index_symbols = ["NIFTY", "BANKNIFTY", "INDIA VIX"]
        result = BackfillResult(symbols_requested=len(index_symbols))

        for symbol in index_symbols:
            progress = await self.backfill_symbol(
                symbol, from_date, to_date, interval
            )
            result.progress[symbol] = progress
            result.total_candles_fetched += progress.candles_fetched
            result.total_candles_stored += progress.candles_stored

            if progress.is_complete:
                result.symbols_completed += 1

        return result
