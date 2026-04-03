"""Stock repository."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.stock import StockModel
from app.db.repositories.base import BaseRepository


class StockRepository(BaseRepository[StockModel]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, StockModel)

    async def find_active(self) -> list[StockModel]:
        stmt = select(StockModel).where(StockModel.is_active.is_(True))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def find_by_symbol(self, symbol: str) -> StockModel | None:
        stmt = select(StockModel).where(StockModel.symbol == symbol)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def find_by_sector(self, sector: str) -> list[StockModel]:
        stmt = select(StockModel).where(StockModel.sector == sector)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
