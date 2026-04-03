"""Candle repository."""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.candle import CandleModel
from app.db.repositories.base import BaseRepository


class CandleRepository(BaseRepository[CandleModel]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, CandleModel)

    async def find_recent(
        self,
        stock_id: str,
        count: int = 50,
        interval_minutes: int = 5,
    ) -> list[CandleModel]:
        stmt = (
            select(CandleModel)
            .where(
                CandleModel.stock_id == stock_id,
                CandleModel.interval_minutes == interval_minutes,
            )
            .order_by(CandleModel.timestamp.desc())
            .limit(count)
        )
        result = await self.session.execute(stmt)
        return list(reversed(result.scalars().all()))

    async def find_by_range(
        self,
        stock_id: str,
        start: datetime,
        end: datetime,
        interval_minutes: int = 5,
    ) -> list[CandleModel]:
        stmt = (
            select(CandleModel)
            .where(
                CandleModel.stock_id == stock_id,
                CandleModel.interval_minutes == interval_minutes,
                CandleModel.timestamp >= start,
                CandleModel.timestamp <= end,
            )
            .order_by(CandleModel.timestamp.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def bulk_upsert(self, candles: list[dict]) -> int:
        """Insert candles, skip on conflict (stock_id + timestamp + interval)."""
        if not candles:
            return 0
        stmt = insert(CandleModel).values(candles)
        stmt = stmt.on_conflict_do_nothing(
            constraint="candles_stock_id_timestamp_key"
        )
        result = await self.session.execute(stmt)
        await self.session.flush()
        return result.rowcount  # type: ignore[return-value]
