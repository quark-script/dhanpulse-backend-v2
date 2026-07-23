"""Enrich the meta-labeled signal table with slicing keys.

Given a signal table (one row per trade, from ``SignalDatasetBuilder``), attach
the dimensions the expectancy analyzer groups on:

- ``tod_bucket``  — time-of-day band from the entry timestamp.
- ``regime``      — market regime on the entry date (from #31's calendar).
- ``vol_tercile`` — the symbol's realised-volatility rank across the universe.
- ``ml_score``    — optional secondary-model probability per row.

Pure transforms — no I/O, no DB. Each enricher returns a new frame and leaves
its input untouched, so the pipeline is safe to compose.
"""

from __future__ import annotations

from datetime import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from app.core.constants import IST
from app.ml.dataset.signal_dataset import SignalDatasetBuilder

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from app.ml.dataset.signal_dataset import SignalDatasetConfig
    from app.strategies.base import BaseStrategy

# Time-of-day band boundaries (left-closed). Anything at/after the last boundary
# is power_hour; the market's 09:15 open means nothing lands before open_drive.
_MORNING_START = time(10, 0)
_MIDDAY_START = time(12, 0)
_POWER_HOUR_START = time(13, 30)

_VOL_TERCILE_LABELS = ("low", "mid", "high")


def _tod_bucket(ts: pd.Timestamp) -> str:
    t = ts.time()
    if t < _MORNING_START:
        return "open_drive"
    if t < _MIDDAY_START:
        return "morning"
    if t < _POWER_HOUR_START:
        return "midday"
    return "power_hour"


def _to_ist_clock(timestamps: pd.Series) -> pd.Series:
    """Normalise to the IST market clock.

    DB candle timestamps are tz-aware UTC; the time-of-day bands are defined on
    the IST trading session, so tz-aware values are converted to IST. Tz-naive
    values (synthetic/backtest fixtures) are already IST wall-clock and left be.
    """
    ts = pd.to_datetime(timestamps)
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert(IST)
    return ts


def enrich_tod_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``tod_bucket`` from each row's entry timestamp (IST market clock)."""
    out = df.copy()
    out["tod_bucket"] = _to_ist_clock(out["timestamp"]).map(_tod_bucket)
    return out


def enrich_regime(df: pd.DataFrame, regime_calendar: pd.Series) -> pd.DataFrame:
    """Add ``regime`` (string value) from the entry date; ``None`` if uncovered."""
    out = df.copy()
    dates = pd.to_datetime(out["timestamp"]).dt.date

    def _lookup(day: Any) -> str | None:
        regime = regime_calendar.get(day)
        return None if regime is None else str(regime)

    out["regime"] = dates.map(_lookup)
    return out


def assign_vol_terciles(
    vol_by_symbol: Mapping[str, float],
) -> dict[str, str]:
    """Rank symbols by volatility into low/mid/high thirds (by count)."""
    if not vol_by_symbol:
        return {}
    ordered = sorted(vol_by_symbol.items(), key=lambda kv: kv[1])
    n = len(ordered)
    result: dict[str, str] = {}
    for i, (symbol, _) in enumerate(ordered):
        tercile = min(2, i * 3 // n)
        result[symbol] = _VOL_TERCILE_LABELS[tercile]
    return result


def enrich_vol_tercile(
    df: pd.DataFrame, terciles: Mapping[str, str]
) -> pd.DataFrame:
    """Add ``vol_tercile`` by mapping each row's symbol to its tercile."""
    out = df.copy()
    out["vol_tercile"] = out["symbol"].map(terciles)
    return out


def enrich_ml_score(
    df: pd.DataFrame, model: Any, feature_cols: Sequence[str]
) -> pd.DataFrame:
    """Add ``ml_score`` — the model's positive-class probability per row."""
    out = df.copy()
    features = out[list(feature_cols)]
    proba = np.asarray(model.predict_proba(features))
    # Accept both sklearn-style 2-D (n, 2) and 1-D P(label=1) outputs.
    out["ml_score"] = proba[:, 1] if proba.ndim == 2 else proba
    return out


def symbol_atr_pct(candles: pd.DataFrame) -> float:
    """Average true range as a percent of mean price, over the whole window.

    A single realised-volatility number per symbol, used only to rank symbols
    into terciles (research attribution) — never as a live/tradable feature, so
    full-window computation is intentional.
    """
    if candles.empty:
        return 0.0
    high = candles["high"].to_numpy(dtype=float)
    low = candles["low"].to_numpy(dtype=float)
    close = candles["close"].to_numpy(dtype=float)
    prev_close = np.concatenate([[close[0]], close[:-1]])
    true_range = np.maximum.reduce(
        [high - low, np.abs(high - prev_close), np.abs(low - prev_close)]
    )
    mean_close = float(close.mean())
    if mean_close == 0:
        return 0.0
    return float(true_range.mean()) / mean_close * 100.0


def build_signal_outcomes(
    candles_by_symbol: Mapping[str, pd.DataFrame],
    *,
    strategies: Sequence[BaseStrategy],
    regime_calendar: pd.Series | None = None,
    model: Any | None = None,
    feature_cols: Sequence[str] | None = None,
    config: SignalDatasetConfig | None = None,
) -> pd.DataFrame:
    """Assemble the meta-labeled signal table and enrich it with slicing keys.

    Runs ``SignalDatasetBuilder`` over the strategy catalog and candle universe,
    then attaches ``tod_bucket`` / ``regime`` / ``vol_tercile`` / optional
    ``ml_score``. Returns an empty frame when no candles or no signals.
    """
    if not candles_by_symbol:
        return pd.DataFrame()

    builder = SignalDatasetBuilder(list(strategies), config=config)
    table = builder.build_from_multiple(dict(candles_by_symbol))
    if table.empty:
        return table

    vol_by_symbol = {
        sym: symbol_atr_pct(candles)
        for sym, candles in candles_by_symbol.items()
    }
    terciles = assign_vol_terciles(vol_by_symbol)
    return enrich(
        table,
        regime_calendar=regime_calendar,
        vol_terciles=terciles,
        model=model,
        feature_cols=feature_cols,
    )


def enrich(
    df: pd.DataFrame,
    *,
    regime_calendar: pd.Series | None = None,
    vol_terciles: Mapping[str, str] | None = None,
    model: Any | None = None,
    feature_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Attach every available slicing key; skip dimensions with no inputs.

    ``tod_bucket`` is always added (it needs only the timestamp). ``regime``,
    ``vol_tercile`` and ``ml_score`` attach only when their inputs are supplied,
    so the lab still runs when VIX data or a trained model is absent.
    """
    out = enrich_tod_bucket(df)
    if regime_calendar is not None:
        out = enrich_regime(out, regime_calendar)
    if vol_terciles is not None:
        out = enrich_vol_tercile(out, vol_terciles)
    if model is not None and feature_cols is not None:
        out = enrich_ml_score(out, model, feature_cols)
    return out
