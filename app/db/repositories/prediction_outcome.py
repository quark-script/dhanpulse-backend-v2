"""Prediction outcome repository — multi-horizon outcome tracking."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.prediction_outcome import PredictionOutcomeModel
from app.db.repositories.base import BaseRepository


class PredictionOutcomeRepository(BaseRepository[PredictionOutcomeModel]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, PredictionOutcomeModel)

    async def find_by_prediction(
        self, prediction_id: str
    ) -> list[PredictionOutcomeModel]:
        """Get all horizon outcomes for a single prediction."""
        stmt = (
            select(PredictionOutcomeModel)
            .where(PredictionOutcomeModel.prediction_id == prediction_id)
            .order_by(PredictionOutcomeModel.horizon_minutes.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def find_by_horizon(
        self,
        horizon_minutes: int,
        *,
        limit: int = 100,
    ) -> list[PredictionOutcomeModel]:
        """Get outcomes for a specific horizon across all predictions."""
        stmt = (
            select(PredictionOutcomeModel)
            .where(PredictionOutcomeModel.horizon_minutes == horizon_minutes)
            .order_by(PredictionOutcomeModel.checked_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def exists_for_prediction_horizon(
        self, prediction_id: str, horizon_minutes: int
    ) -> bool:
        """Check if an outcome already exists for this prediction + horizon."""
        stmt = select(PredictionOutcomeModel.id).where(
            PredictionOutcomeModel.prediction_id == prediction_id,
            PredictionOutcomeModel.horizon_minutes == horizon_minutes,
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def find_missing_predictions(
        self,
        prediction_ids: list[str],
        horizon_minutes: int,
    ) -> list[str]:
        """Return prediction IDs that don't have an outcome at this horizon."""
        if not prediction_ids:
            return []
        stmt = (
            select(PredictionOutcomeModel.prediction_id)
            .where(
                PredictionOutcomeModel.prediction_id.in_(prediction_ids),
                PredictionOutcomeModel.horizon_minutes == horizon_minutes,
            )
        )
        result = await self.session.execute(stmt)
        existing = {row for row in result.scalars().all()}
        return [pid for pid in prediction_ids if pid not in existing]
