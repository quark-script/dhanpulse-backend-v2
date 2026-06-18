"""Position sizing models for backtesting capital allocation (issue #32).

Sizing methods, from simplest to most adaptive:
  - FixedQuantitySizer: ignores capital entirely (baseline/control).
  - FixedFractionalSizer: risk a fixed % of capital per trade, sized off
    the strategy's own stop-loss distance.
  - ATRBasedSizer: risk a fixed % of capital per trade, sized off ATR
    (volatility) instead of the strategy's stop — normalizes risk across
    symbols/regimes independent of how tight or wide each strategy's stop
    happens to be.
  - KellySizer: Kelly criterion from a strategy's historical win rate and
    win/loss ratio, with a half-Kelly safety multiplier (full Kelly is
    known to oversize in practice when the win-rate/ratio inputs are
    themselves estimates, not certainties).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class PositionSizer(Protocol):
    def size(
        self, capital: float, price: float, stop_loss: float | None, atr: float | None = None
    ) -> int: ...


@dataclass
class FixedQuantitySizer:
    """Always trade the same number of shares, regardless of capital."""

    quantity: int = 1

    def size(
        self, capital: float, price: float, stop_loss: float | None, atr: float | None = None
    ) -> int:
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

    def size(
        self, capital: float, price: float, stop_loss: float | None, atr: float | None = None
    ) -> int:
        if price <= 0 or capital <= 0 or stop_loss is None:
            return 0
        risk_per_share = abs(price - stop_loss)
        if risk_per_share <= 0:
            return 0
        qty_by_risk = int((capital * self.risk_pct / 100) / risk_per_share)
        qty_by_capital = int((capital * self.max_capital_pct / 100) / price)
        return max(0, min(qty_by_risk, qty_by_capital))


@dataclass
class ATRBasedSizer:
    """Risk a fixed % of capital per trade, sized off ATR instead of the stop.

    quantity = (capital * risk_pct) / (atr_multiple * atr), capped so the
    position's notional value never exceeds max_capital_pct of capital.
    Returns 0 if no ATR value is available (e.g. insufficient warmup) —
    callers must supply ATR computed from recent candles, since this sizer
    has no candle access of its own.
    """

    risk_pct: float = 1.0
    atr_multiple: float = 2.0
    max_capital_pct: float = 20.0

    def size(
        self, capital: float, price: float, stop_loss: float | None, atr: float | None = None
    ) -> int:
        if price <= 0 or capital <= 0 or atr is None or atr <= 0:
            return 0
        risk_per_share = self.atr_multiple * atr
        qty_by_risk = int((capital * self.risk_pct / 100) / risk_per_share)
        qty_by_capital = int((capital * self.max_capital_pct / 100) / price)
        return max(0, min(qty_by_risk, qty_by_capital))


@dataclass
class KellySizer:
    """Kelly criterion sizing from a strategy's historical win rate / win-loss ratio.

    f* = win_rate - (1 - win_rate) / win_loss_ratio   (fraction of capital to risk)

    Applies a safety_fraction (default 0.5 = half-Kelly) since full Kelly
    oversizes badly when win_rate/win_loss_ratio are estimates rather than
    known probabilities. win_rate and win_loss_ratio must come from prior
    backtest/walk-forward results for the strategy being sized — this class
    has no way to estimate them itself.
    """

    win_rate: float
    win_loss_ratio: float
    safety_fraction: float = 0.5
    max_capital_pct: float = 20.0

    def size(
        self, capital: float, price: float, stop_loss: float | None, atr: float | None = None
    ) -> int:
        if price <= 0 or capital <= 0 or self.win_loss_ratio <= 0:
            return 0
        kelly_fraction = self.win_rate - (1 - self.win_rate) / self.win_loss_ratio
        kelly_fraction = max(0.0, kelly_fraction) * self.safety_fraction
        capital_pct = min(kelly_fraction * 100, self.max_capital_pct)
        return int((capital * capital_pct / 100) / price)
