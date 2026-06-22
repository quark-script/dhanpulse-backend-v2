"""Paper trade repository — persistence and read-back for paper-trading runs."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.paper_trade import PaperTradeModel
from app.db.repositories.base import BaseRepository


class PaperTradeRepository(BaseRepository[PaperTradeModel]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, PaperTradeModel)

    async def find_by_run(self, run_id: str) -> list[PaperTradeModel]:
        """All trades for one paper-trading run, oldest close first."""
        stmt = (
            select(PaperTradeModel)
            .where(PaperTradeModel.run_id == run_id)
            .order_by(PaperTradeModel.closed_at.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
