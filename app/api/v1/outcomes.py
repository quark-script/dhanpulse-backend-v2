"""Outcome tracking endpoints."""

from fastapi import APIRouter

from app.api.deps import DBSessionDep
from app.api.schemas.outcomes import PredictionOutcomeResponse, TrackOutcomesResponse
from app.db.repositories.prediction_outcome import PredictionOutcomeRepository
from app.services.multi_horizon_outcome import MultiHorizonOutcomeService

router = APIRouter(prefix="/outcomes", tags=["outcomes"])


@router.post("/track", response_model=TrackOutcomesResponse)
async def track_pending_outcomes(
    session: DBSessionDep,
    limit: int = 50,
) -> TrackOutcomesResponse:
    """Track outcomes for recent predictions that are missing them.

    This endpoint is called by the scheduler after enough time has elapsed,
    or can be triggered manually. It finds predictions from the last 24 hours
    that don't have outcomes yet and computes multi-horizon labels.
    """
    service = MultiHorizonOutcomeService(session)
    result = await service.track_all_pending(limit=limit)
    return TrackOutcomesResponse(**result)


@router.get(
    "/prediction/{prediction_id}",
    response_model=list[PredictionOutcomeResponse],
)
async def get_prediction_outcomes(
    prediction_id: str,
    session: DBSessionDep,
) -> list[PredictionOutcomeResponse]:
    """Get all horizon outcomes for a specific prediction."""
    repo = PredictionOutcomeRepository(session)
    outcomes = await repo.find_by_prediction(prediction_id)
    return [PredictionOutcomeResponse.model_validate(o) for o in outcomes]
