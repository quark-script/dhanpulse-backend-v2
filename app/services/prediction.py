"""Prediction service — generates predictions and stores feature snapshots.

This is the Python equivalent of the old TypeScript prediction.service.ts.
It orchestrates: fetch candles → compute indicators → generate signals →
store predictions with feature snapshots.
"""

from datetime import datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import IST
from app.db.models.prediction import PredictionModel
from app.db.repositories.candle import CandleRepository
from app.db.repositories.prediction import PredictionRepository
from app.db.repositories.stock import StockRepository

logger = structlog.get_logger()


class PredictionService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.stock_repo = StockRepository(session)
        self.candle_repo = CandleRepository(session)
        self.prediction_repo = PredictionRepository(session)

    async def create_prediction(
        self,
        *,
        stock_id: str,
        direction: str,
        conviction_score: float,
        price_at_prediction: float,
        predicted_at: datetime | None = None,
        strategy_id: str | None = None,
        ml_score: float | None = None,
        ml_model_version: str | None = None,
        entry_price: float | None = None,
        stop_loss: float | None = None,
        target_price: float | None = None,
        feature_snapshot: dict[str, float] | None = None,
        indicators: dict[str, int | float | None] | None = None,
    ) -> PredictionModel:
        """Create a prediction with feature snapshot and strategy metadata.

        Args:
            stock_id: UUID of the stock
            direction: LONG, SHORT, or NO_SIGNAL
            conviction_score: -10 to +10
            price_at_prediction: current price at signal time
            predicted_at: signal timestamp (defaults to now IST)
            strategy_id: which strategy generated this signal
            ml_score: ML model probability/score
            ml_model_version: version string of ML model
            entry_price: recommended entry price
            stop_loss: recommended stop loss price
            target_price: recommended target price
            feature_snapshot: dict of feature name → value at signal time
            indicators: dict with vwap_signal, rsi_signal, rsi_value, etc.
        """
        now = predicted_at or datetime.now(IST)
        indicators = indicators or {}

        prediction = await self.prediction_repo.create(
            stock_id=stock_id,
            predicted_at=now,
            direction=direction,
            conviction_score=conviction_score,
            price_at_prediction=price_at_prediction,
            # Strategy & ML
            strategy_id=strategy_id,
            ml_score=ml_score,
            ml_model_version=ml_model_version,
            # Price levels
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            # Feature snapshot (JSONB)
            feature_snapshot=feature_snapshot,
            # Legacy indicator signals
            vwap_signal=indicators.get("vwap_signal"),
            rsi_signal=indicators.get("rsi_signal"),
            rsi_value=indicators.get("rsi_value"),
            ema_signal=indicators.get("ema_signal"),
            volume_signal=indicators.get("volume_signal"),
            volume_ratio=indicators.get("volume_ratio"),
            supertrend_signal=indicators.get("supertrend_signal"),
            # Index alignment
            nifty_direction=indicators.get("nifty_direction"),
            sector_direction=indicators.get("sector_direction"),
            indicators_snapshot=indicators.get("indicators_snapshot"),
        )

        logger.info(
            "prediction_created",
            prediction_id=prediction.id,
            stock_id=stock_id,
            direction=direction,
            conviction=conviction_score,
            strategy=strategy_id,
            has_features=feature_snapshot is not None,
        )

        return prediction

    async def get_recent(
        self,
        *,
        stock_id: str | None = None,
        direction: str | None = None,
        min_conviction: float | None = None,
        limit: int = 20,
    ) -> list[PredictionModel]:
        return await self.prediction_repo.find_recent(
            stock_id=stock_id,
            direction=direction,
            min_conviction=min_conviction,
            limit=limit,
        )
