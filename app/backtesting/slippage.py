"""Slippage models — adjust simulated fill price away from the requested price.

All models return the actual fill price for a buy or sell action. Direction
of the adjustment is always adverse to the trader (a buy fills higher, a
sell fills lower), since that's the realistic assumption for market/stop
orders during execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Protocol

from app.domain.enums import DirectionType

# Indian market noise windows (see CLAUDE.md) — wider spreads/more slippage.
OPENING_NOISE_END = time(9, 30)
CLOSING_NOISE_START = time(14, 30)


def _is_buy(direction: DirectionType, is_entry: bool) -> bool:
    """LONG entry / SHORT exit are buys; LONG exit / SHORT entry are sells."""
    return (direction == DirectionType.LONG) == is_entry


class SlippageModel(Protocol):
    def apply(
        self,
        price: float,
        direction: DirectionType,
        is_entry: bool,
        candle_volume: float = 0.0,
        quantity: int = 1,
        candle_time: time | None = None,
    ) -> float: ...


@dataclass
class NoSlippage:
    """Fills exactly at the requested price."""

    def apply(
        self,
        price: float,
        direction: DirectionType,
        is_entry: bool,
        candle_volume: float = 0.0,
        quantity: int = 1,
        candle_time: time | None = None,
    ) -> float:
        return price


@dataclass
class FixedSlippage:
    """Constant adverse slippage in basis points."""

    bps: float = 2.0

    def apply(
        self,
        price: float,
        direction: DirectionType,
        is_entry: bool,
        candle_volume: float = 0.0,
        quantity: int = 1,
        candle_time: time | None = None,
    ) -> float:
        adj = self.bps / 10_000
        return price * (1 + adj) if _is_buy(direction, is_entry) else price * (1 - adj)


@dataclass
class VolumeProportionalSlippage:
    """Slippage grows with order size relative to the candle's traded volume.

    Models market impact: a fixed base spread plus an extra component that
    scales with quantity / candle_volume (participation rate).
    """

    base_bps: float = 1.0
    impact_coefficient: float = 50.0  # bps per 100% participation rate

    def apply(
        self,
        price: float,
        direction: DirectionType,
        is_entry: bool,
        candle_volume: float = 0.0,
        quantity: int = 1,
        candle_time: time | None = None,
    ) -> float:
        participation = quantity / candle_volume if candle_volume > 0 else 0.0
        total_bps = self.base_bps + self.impact_coefficient * participation
        adj = total_bps / 10_000
        return price * (1 + adj) if _is_buy(direction, is_entry) else price * (1 - adj)


@dataclass
class TimeDependentSlippage:
    """Slippage widens during the opening/closing noise windows.

    Base spread applies mid-session; a multiplier kicks in during the
    9:15-9:30 opening window and the 2:30-3:30 closing window, where
    spreads are wider and price action is noisier.
    """

    base_bps: float = 1.5
    noise_window_multiplier: float = 3.0

    def apply(
        self,
        price: float,
        direction: DirectionType,
        is_entry: bool,
        candle_volume: float = 0.0,
        quantity: int = 1,
        candle_time: time | None = None,
    ) -> float:
        bps = self.base_bps
        if candle_time is not None and (
            candle_time <= OPENING_NOISE_END or candle_time >= CLOSING_NOISE_START
        ):
            bps *= self.noise_window_multiplier
        adj = bps / 10_000
        return price * (1 + adj) if _is_buy(direction, is_entry) else price * (1 - adj)
