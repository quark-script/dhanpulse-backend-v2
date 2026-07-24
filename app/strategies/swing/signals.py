"""Swing signal rules — long-only, daily bars.

Pure functions: daily OHLCV in, boolean entry/exit_signal columns out.
Execution semantics (t+1 open fills, trailing stops, time stops) live in
app/research/swing_sim.py; each family's stop parameters ride along in
SwingRules. See docs/superpowers/specs/2026-07-23-swing-edge-discovery-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.indicators.rsi import RSIIndicator


@dataclass(frozen=True)
class SwingRules:
    strategy_id: str
    time_stop_days: int | None
    atr_trail_mult: float | None


PULLBACK = SwingRules("swing_pullback", time_stop_days=10, atr_trail_mult=None)
BREAKOUT = SwingRules("swing_breakout_52w", time_stop_days=40, atr_trail_mult=2.0)
MOMENTUM = SwingRules("swing_momentum_rank", time_stop_days=None, atr_trail_mult=None)


def _frame(entry: pd.Series, exit_signal: pd.Series, index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry": entry.fillna(False).astype(bool).to_numpy(),
            "exit_signal": exit_signal.fillna(False).astype(bool).to_numpy(),
        },
        index=index,
    )


def pullback_signals(daily: pd.DataFrame) -> pd.DataFrame:
    """Uptrend (close > 200-DMA) + sharp dip (RSI(2) < 10); exit close > 5-DMA."""
    close = daily["close"]
    sma200 = close.rolling(200).mean()
    rsi2 = RSIIndicator(period=2).compute(daily)
    entry = (close > sma200) & (rsi2 < 10)
    exit_signal = close > close.rolling(5).mean()
    return _frame(entry, exit_signal, daily.index)


def breakout_signals(daily: pd.DataFrame) -> pd.DataFrame:
    """New 250-day closing high on >=1.5x average volume; exits via trail/time."""
    close = daily["close"]
    prior_high = close.rolling(250).max().shift(1)
    vol_avg = daily["volume"].rolling(20).mean()
    entry = (close > prior_high) & (daily["volume"] > 1.5 * vol_avg)
    exit_signal = pd.Series(False, index=daily.index)
    return _frame(entry, exit_signal, daily.index)


def momentum_signals(
    daily_by_symbol: dict[str, pd.DataFrame],
    *,
    top_n: int = 20,
    hold_rank: int = 40,
    lookback: int = 126,
    skip: int = 5,
) -> dict[str, pd.DataFrame]:
    """Cross-sectional momentum, weekly rebalance.

    On each week's last trading day, rank the universe by lookback-return
    skipping the most recent `skip` days. Enter names ranked <= top_n; flag
    exit for held names ranked > hold_rank (or with no data).
    """
    closes = pd.DataFrame(
        {
            sym: df.set_index(pd.to_datetime(df["timestamp"]))["close"]
            for sym, df in daily_by_symbol.items()
        }
    ).sort_index()

    momentum = closes.shift(skip) / closes.shift(lookback) - 1.0
    rank = momentum.rank(axis=1, ascending=False)

    week = closes.index.isocalendar().week.to_numpy()
    is_rebalance = pd.Series(
        np.append(week[1:] != week[:-1], True), index=closes.index
    )

    entry_wide = rank.le(top_n).mul(is_rebalance, axis=0).astype(bool)
    exit_wide = (
        (rank.gt(hold_rank) | rank.isna()).mul(is_rebalance, axis=0).astype(bool)
    )

    out: dict[str, pd.DataFrame] = {}
    for sym, df in daily_by_symbol.items():
        ts = pd.to_datetime(df["timestamp"])
        out[sym] = pd.DataFrame(
            {
                # reindex with the tz-aware Timestamp values (a numpy
                # datetime64 array would drop tz and miss every row)
                "entry": entry_wide[sym].reindex(ts).fillna(False).to_numpy(),
                "exit_signal": exit_wide[sym].reindex(ts).fillna(False).to_numpy(),
            },
            index=df.index,
        )
    return out
