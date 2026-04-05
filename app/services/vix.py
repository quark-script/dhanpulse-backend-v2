"""India VIX service — regime detection and VIX data management.

India VIX levels:
  LOW      < 13   — Low volatility, good for mean reversion
  NORMAL   13-20  — Normal conditions
  HIGH     20-25  — Elevated volatility, tighten stops
  EXTREME  > 25   — Crisis-level, reduce position sizes or stay flat
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from app.core.constants import IST
from app.data_providers.dhan.provider import DhanDataProvider
from app.domain.enums import VIXLevel

logger = logging.getLogger(__name__)

# VIX level thresholds
VIX_LOW_THRESHOLD = 13.0
VIX_NORMAL_THRESHOLD = 20.0
VIX_HIGH_THRESHOLD = 25.0


def classify_vix(vix_value: float) -> VIXLevel:
    """Classify a VIX reading into a regime level."""
    if vix_value < VIX_LOW_THRESHOLD:
        return VIXLevel.LOW
    if vix_value < VIX_NORMAL_THRESHOLD:
        return VIXLevel.NORMAL
    if vix_value < VIX_HIGH_THRESHOLD:
        return VIXLevel.HIGH
    return VIXLevel.EXTREME


def vix_position_scale(vix_level: VIXLevel) -> float:
    """Suggested position size multiplier for a VIX regime.

    Returns a factor between 0.0 and 1.0 to scale position sizes.
    """
    return {
        VIXLevel.LOW: 1.0,
        VIXLevel.NORMAL: 0.8,
        VIXLevel.HIGH: 0.5,
        VIXLevel.EXTREME: 0.2,
    }[vix_level]


class VIXService:
    """Fetch and analyze India VIX data."""

    def __init__(self, provider: DhanDataProvider) -> None:
        self._provider = provider
        self._last_vix: float | None = None
        self._last_level: VIXLevel | None = None
        self._last_updated: datetime | None = None

    @property
    def current_vix(self) -> float | None:
        return self._last_vix

    @property
    def current_level(self) -> VIXLevel | None:
        return self._last_level

    async def fetch_current_vix(self) -> float:
        """Fetch the latest India VIX value from Dhan.

        Uses LTP endpoint for India VIX (security ID 21, IDX_I segment).
        """
        ltp_data = await self._provider.fetch_ltp(["INDIA VIX"])
        vix_value = ltp_data.get("INDIA VIX", 0.0)

        if vix_value > 0:
            self._last_vix = vix_value
            self._last_level = classify_vix(vix_value)
            self._last_updated = datetime.now(IST)
            logger.info(
                "VIX updated: %.2f (%s)", vix_value, self._last_level
            )
        else:
            logger.warning("Failed to fetch VIX — received 0 or missing data")

        return vix_value

    async def fetch_vix_history(
        self,
        days: int = 30,
        interval: str = "5",
    ) -> list[tuple[datetime, float]]:
        """Fetch historical VIX candle data.

        Returns list of (timestamp, close) tuples.
        """
        response = await self._provider.fetch_ohlcv(
            "INDIA VIX", interval, count=days * 75
        )
        return [
            (c.timestamp, c.close) for c in response.candles
        ]

    def get_regime(self, vix_value: float | None = None) -> VIXLevel:
        """Get current VIX regime.

        Uses cached value if no explicit value provided.
        """
        if vix_value is not None:
            return classify_vix(vix_value)
        if self._last_level is not None:
            return self._last_level
        return VIXLevel.NORMAL  # Default if no data available

    def should_reduce_exposure(self) -> bool:
        """Check if VIX regime warrants reduced exposure."""
        level = self._last_level or VIXLevel.NORMAL
        return level in (VIXLevel.HIGH, VIXLevel.EXTREME)

    def is_stale(self, max_age_minutes: int = 10) -> bool:
        """Check if VIX data is stale."""
        if self._last_updated is None:
            return True
        age = datetime.now(IST) - self._last_updated
        return age > timedelta(minutes=max_age_minutes)
