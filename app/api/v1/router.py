"""API v1 router — aggregates all sub-routers."""

from fastapi import APIRouter

from app.api.v1 import health, outcomes, predictions, stocks

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(stocks.router)
api_router.include_router(predictions.router)
api_router.include_router(outcomes.router)
