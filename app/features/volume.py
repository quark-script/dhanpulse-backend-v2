"""Volume features — relative volume, spikes, cumulative volume."""

import pandas as pd

COLUMNS = [
    "rel_volume_20",
    "volume_sma_20",
    "volume_spike",
    "cum_volume_pct",
]


class VolumeFeatures:
    def __init__(self, sma_period: int = 20, spike_threshold: float = 2.0) -> None:
        self._sma_period = sma_period
        self._spike_threshold = spike_threshold

    @property
    def name(self) -> str:
        return "volume"

    @property
    def columns(self) -> list[str]:
        return COLUMNS

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=candles.index)
        vol = candles["volume"].astype(float)

        # 20-period SMA of volume
        vol_sma = vol.rolling(self._sma_period, min_periods=1).mean()
        result["volume_sma_20"] = vol_sma

        # Relative volume (current / SMA)
        result["rel_volume_20"] = vol / vol_sma.replace(0, float("nan"))

        # Volume spike (>2x average)
        result["volume_spike"] = (
            result["rel_volume_20"] >= self._spike_threshold
        ).astype(float)

        # Cumulative volume as % of day total (resets per day if timestamp available)
        if "timestamp" in candles.columns:
            ts = pd.to_datetime(candles["timestamp"])
            dates = ts.dt.date
            cum_vol = vol.groupby(dates).cumsum()
            day_total = vol.groupby(dates).transform("sum")
            result["cum_volume_pct"] = cum_vol / day_total.replace(0, float("nan"))
        else:
            cum_vol = vol.cumsum()
            result["cum_volume_pct"] = cum_vol / cum_vol.iloc[-1] if cum_vol.iloc[-1] > 0 else 0

        return result
