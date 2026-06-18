"""Position sizing models for backtesting capital allocation.

Sophisticated sizing (Kelly, vol-targeting) belongs to the live risk engine
(#32). Here we just need enough to make the backtester capital-aware
instead of trading a hardcoded fixed quantity regardless of account size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class PositionSizer(Protocol):
    def size(self, capital: float, price: float, stop_loss: float | None) -> int: ...


@dataclass
class FixedQuantitySizer:
    """Always trade the same number of shares, regardless of capital."""

    quantity: int = 1

    def size(self, capital: float, price: float, stop_loss: float | None) -> int:
        return self.quantity


@dataclass
class FixedFractionalSizer:
    """Risk a fixed % of capital per trade, sized off the stop-loss distance.

    quantity = (capital * risk_pct) / |entry - stop_loss|, capped so the
    position's notional value never exceeds max_capital_pct of capital
    (protects against very tight stops sizing up to an unrealistic position).
    """

    risk_pct: float = 1.0
    max_capital_pct: float = 20.0

    def size(self, capital: float, price: float, stop_loss: float | None) -> int:
        if price <= 0 or capital <= 0 or stop_loss is None:
            return 0
        risk_per_share = abs(price - stop_loss)
        if risk_per_share <= 0:
            return 0
        qty_by_risk = int((capital * self.risk_pct / 100) / risk_per_share)
        qty_by_capital = int((capital * self.max_capital_pct / 100) / price)
        return max(0, min(qty_by_risk, qty_by_capital))
