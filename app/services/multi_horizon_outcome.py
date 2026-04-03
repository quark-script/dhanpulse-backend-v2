"""Multi-horizon outcome service.

Tracks prediction outcomes at 5/10/15/30/60 minute horizons with:
- Cost-adjusted net returns
- MFE/MAE path analysis
- Target/stop evaluation at 1:1, 1.5:1, 2:1 R:R
"""

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.prediction import PredictionModel
from app.db.repositories.candle import CandleRepository
from app.db.repositories.prediction import PredictionRepository
from app.db.repositories.prediction_outcome import PredictionOutcomeRepository
from app.labels.label_generator import HORIZONS, compute_labels_for_signal

logger = structlog.get_logger()

# Default quantity for cost calculation
DEFAULT_QUANTITY = 100


class MultiHorizonOutcomeService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.prediction_repo = PredictionRepository(session)
        self.candle_repo = CandleRepository(session)
        self.outcome_repo = PredictionOutcomeRepository(session)

    async def track_outcomes_for_prediction(
        self, prediction: PredictionModel
    ) -> int:
        """Compute and store outcomes for all available horizons.

        Returns number of new outcomes created.
        """
        signal_price = prediction.price_at_prediction
        if not signal_price or signal_price <= 0:
            logger.warning(
                "skip_outcome_no_price",
                prediction_id=prediction.id,
            )
            return 0

        # Get candles after the prediction
        candles = await self.candle_repo.find_recent(
            stock_id=prediction.stock_id,
            count=100,  # enough for 60-min horizon at 5-min intervals
        )

        if not candles:
            return 0

        # Find candles AFTER prediction time
        import pandas as pd

        df = pd.DataFrame(
            [
                {
                    "timestamp": c.timestamp,
                    "open": c.open,
                    "high": c.high,
                    "low": c.low,
                    "close": c.close,
                    "volume": c.volume,
                }
                for c in candles
            ]
        )

        predicted_at = prediction.predicted_at
        candles_after = df[df["timestamp"] > predicted_at].sort_values("timestamp")

        if candles_after.empty:
            return 0

        # Determine stop loss from prediction if available
        stop_loss_pct = None
        if prediction.stop_loss and signal_price > 0:
            stop_loss_pct = abs(prediction.stop_loss - signal_price) / signal_price * 100

        # Compute labels
        direction = prediction.direction or "LONG"
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction=direction,
            candles_after=candles_after.reset_index(drop=True),
            quantity=DEFAULT_QUANTITY,
            stop_loss_pct=stop_loss_pct,
        )

        # Store outcomes (skip already-existing horizons)
        created = 0
        for label in labels:
            exists = await self.outcome_repo.exists_for_prediction_horizon(
                prediction.id, label.horizon_minutes
            )
            if exists:
                continue

            await self.outcome_repo.create(
                prediction_id=prediction.id,
                horizon_minutes=label.horizon_minutes,
                return_pct=label.return_pct,
                actual_direction=label.actual_direction.value,
                net_return_pct=label.net_return_pct,
                round_trip_cost_pct=label.round_trip_cost_pct,
                mfe_pct=label.mfe_pct,
                mae_pct=label.mae_pct,
                time_to_mfe_minutes=label.time_to_mfe_minutes,
                hit_target_1r=label.hit_target_1r,
                hit_target_1_5r=label.hit_target_1_5r,
                hit_target_2r=label.hit_target_2r,
            )
            created += 1

        if created > 0:
            logger.info(
                "outcomes_tracked",
                prediction_id=prediction.id,
                horizons_created=created,
                direction=direction,
            )

        return created

    async def track_all_pending(self, limit: int = 50) -> dict[str, int]:
        """Find predictions missing outcomes and track them.

        Returns summary: {"predictions_checked": N, "outcomes_created": M}
        """
        from datetime import datetime, timedelta

        from app.core.constants import IST

        # Look at predictions from the last 24 hours
        since = datetime.now(IST) - timedelta(hours=24)
        predictions = await self.prediction_repo.find_pending_outcomes(since)

        total_created = 0
        checked = 0

        for prediction in predictions[:limit]:
            # Only process predictions with enough time elapsed for at least
            # the shortest horizon (5 min)
            elapsed = (datetime.now(IST) - prediction.predicted_at.astimezone(IST)).total_seconds()
            if elapsed < HORIZONS[0] * 60:
                continue

            created = await self.track_outcomes_for_prediction(prediction)
            total_created += created
            checked += 1

        return {
            "predictions_checked": checked,
            "outcomes_created": total_created,
        }
