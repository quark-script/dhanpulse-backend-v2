"""Prediction endpoints."""

from fastapi import APIRouter, Query

from app.api.deps import DBSessionDep
from app.api.schemas.predictions import PredictionResponse
from app.db.repositories.prediction import PredictionRepository

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.get("", response_model=list[PredictionResponse])
async def list_predictions(
    session: DBSessionDep,
    direction: str | None = None,
    min_conviction: float | None = None,
    limit: int = Query(default=20, le=100),
) -> list[PredictionResponse]:
    repo = PredictionRepository(session)
    predictions = await repo.find_recent(
        direction=direction,
        min_conviction=min_conviction,
        limit=limit,
    )
    return [PredictionResponse.model_validate(p) for p in predictions]
