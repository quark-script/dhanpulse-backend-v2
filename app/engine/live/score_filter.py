"""ML score filter — pluggable gate that scores rule-based signals.

The live loop runs rule strategies first, then asks a ``ScoreFilter`` whether
each signal is worth executing. This is the seam where a trained classifier's
``predict_proba`` plugs in (issue #29's deferred batch-scoring work). Until
then the default ``PassThroughScoreFilter`` accepts every signal, so the loop
is complete and ML drops in without touching the orchestration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from app.backtesting.regime import MarketRegime
from app.indicators.atr import ATRIndicator

if TYPE_CHECKING:
    from app.domain.prediction import Signal


@dataclass
class ScoreResult:
    """Outcome of scoring a single signal."""

    accepted: bool
    score: float | None = None
    reason: str = ""


class ScoreFilter(Protocol):
    def evaluate(self, signal: Signal, candles: pd.DataFrame) -> ScoreResult:
        """Score a signal; ``accepted=False`` blocks it from execution."""
        ...


class PassThroughScoreFilter:
    """Default no-op filter — accepts every signal, attaches no score."""

    def evaluate(self, signal: Signal, candles: pd.DataFrame) -> ScoreResult:
        return ScoreResult(accepted=True, score=None, reason="no ML filter")


class VolatilityRegimeFilter:
    """Admit only the proven pocket: mean_reversion signals on a volatile day
    with high realised volatility (atr_pct >= floor).

    The Edge Discovery Lab found this is the sole net-of-cost-positive slice
    across the strategy catalog. See
    docs/superpowers/specs/2026-07-04-volatility-gated-mean-reversion-design.md.
    """

    def __init__(
        self,
        regime_calendar: pd.Series,
        *,
        min_atr_pct: float = 0.30,
        strategy_id: str = "mean_reversion",
        require_regime: MarketRegime = MarketRegime.VOLATILE,
    ) -> None:
        self._calendar = regime_calendar
        self._min_atr_pct = min_atr_pct
        self._strategy_id = strategy_id
        self._require_regime = require_regime
        self._atr = ATRIndicator(period=14)

    def evaluate(self, signal: Signal, candles: pd.DataFrame) -> ScoreResult:
        if signal.strategy_id != self._strategy_id:
            return ScoreResult(accepted=False, reason="not target strategy")

        ts = signal.timestamp
        if ts is None:
            # The live loop's aggregated frame carries time as a DatetimeIndex
            # with no "timestamp" column; offline/backtest frames use a column.
            if "timestamp" in candles.columns:
                ts = candles["timestamp"].iloc[-1]
            else:
                ts = candles.index[-1]
        day = pd.Timestamp(ts).date()

        if self._calendar.get(day) != self._require_regime:
            return ScoreResult(accepted=False, reason="regime not volatile")

        atr = self._atr.compute(candles)
        if atr.empty or pd.isna(atr.iloc[-1]):
            return ScoreResult(
                accepted=False, reason="insufficient candles for atr"
            )
        last_atr = atr.iloc[-1]
        atr_pct = float(last_atr / candles["close"].iloc[-1] * 100)
        if atr_pct < self._min_atr_pct:
            return ScoreResult(accepted=False, reason="atr_pct below floor")

        return ScoreResult(accepted=True, score=atr_pct, reason="pocket")
