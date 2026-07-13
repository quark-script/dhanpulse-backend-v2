"""VWAP (Volume Weighted Average Price) indicator.

Session-anchored: VWAP is a per-trading-day statistic, so the cumulative
sums reset at each IST calendar-day boundary. Without the reset, a
multi-day backtest frame silently turns "VWAP" into a multi-year
volume-weighted average — which is what invalidated the first Edge
Discovery Lab runs (see app/research/FINDINGS.md).

Computed manually to avoid pandas-ta's DatetimeIndex requirement.
VWAP = cumulative(typical_price * volume) / cumulative(volume), per day.
"""

import pandas as pd

IST_TZ = "Asia/Kolkata"


def _session_keys(candles: pd.DataFrame) -> pd.Series | None:
    """Per-row IST calendar date used to anchor VWAP sessions.

    Prefers a "timestamp" column, falls back to a DatetimeIndex (the live
    loop's aggregated frame), else None (no date info — treat the whole
    frame as one session).
    """
    if "timestamp" in candles.columns:
        ts = pd.to_datetime(candles["timestamp"])
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert(IST_TZ)
        return pd.Series(ts.dt.date, index=candles.index)
    if isinstance(candles.index, pd.DatetimeIndex):
        idx = candles.index
        if idx.tz is not None:
            idx = idx.tz_convert(IST_TZ)
        return pd.Series(idx.date, index=candles.index)
    return None


class VWAPIndicator:
    @property
    def name(self) -> str:
        return "vwap"

    def compute(self, candles: pd.DataFrame) -> pd.Series:
        typical_price = (candles["high"] + candles["low"] + candles["close"]) / 3
        vol = candles["volume"].astype(float)
        tp_vol = typical_price * vol

        days = _session_keys(candles)
        if days is None:
            cum_tp_vol = tp_vol.cumsum()
            cum_vol = vol.cumsum()
        else:
            cum_tp_vol = tp_vol.groupby(days).cumsum()
            cum_vol = vol.groupby(days).cumsum()

        result = cum_tp_vol / cum_vol.replace(0, float("nan"))
        result.name = self.name
        return result

    def get_signal(self, candles: pd.DataFrame) -> float:
        vwap = self.compute(candles)
        if vwap.dropna().empty:
            return 0.0
        last_close = candles["close"].iloc[-1]
        last_vwap = vwap.dropna().iloc[-1]
        if last_vwap == 0:
            return 0.0
        dist_pct = (last_close - last_vwap) / last_vwap * 100
        return max(-1.0, min(1.0, dist_pct * 5))
