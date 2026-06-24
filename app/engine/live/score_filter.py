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

if TYPE_CHECKING:
    import pandas as pd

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
