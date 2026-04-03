"""Risk manager protocol — pre-trade risk checks."""

from typing import Protocol

from app.domain.prediction import Signal
from app.domain.risk import RiskCheck


class IRiskManager(Protocol):
    def check(self, signal: Signal) -> RiskCheck:
        """Run pre-trade risk checks on a signal."""
        ...

    def is_trading_allowed(self) -> bool:
        """Check if trading is globally allowed (no circuit breakers)."""
        ...
