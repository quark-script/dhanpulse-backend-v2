"""Prediction repository."""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.prediction import PredictionModel
from app.db.repositories.base import BaseRepository


class PredictionRepository(BaseRepository[PredictionModel]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, PredictionModel)

    async def find_recent(
        self,
        *,
        stock_id: str | None = None,
        direction: str | None = None,
        min_conviction: float | None = None,
        limit: int = 20,
    ) -> list[PredictionModel]:
        stmt = select(PredictionModel)
        if stock_id:
            stmt = stmt.where(PredictionModel.stock_id == stock_id)
        if direction:
            stmt = stmt.where(PredictionModel.direction == direction)
        if min_conviction is not None:
            stmt = stmt.where(PredictionModel.conviction_score >= min_conviction)
        stmt = stmt.order_by(PredictionModel.created_at.desc()).limit(limit)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def find_pending_outcomes(
        self, since: datetime
    ) -> list[PredictionModel]:
        """Find predictions created since the given time."""
        stmt = (
            select(PredictionModel)
            .where(PredictionModel.created_at >= since)
            .order_by(PredictionModel.created_at.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
