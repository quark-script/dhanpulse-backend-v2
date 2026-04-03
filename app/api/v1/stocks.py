"""Stock endpoints."""

from fastapi import APIRouter

from app.api.deps import DBSessionDep
from app.api.schemas.stocks import StockResponse
from app.db.repositories.stock import StockRepository

router = APIRouter(prefix="/stocks", tags=["stocks"])


@router.get("", response_model=list[StockResponse])
async def list_stocks(session: DBSessionDep) -> list[StockResponse]:
    repo = StockRepository(session)
    stocks = await repo.find_active()
    return [StockResponse.model_validate(s) for s in stocks]
