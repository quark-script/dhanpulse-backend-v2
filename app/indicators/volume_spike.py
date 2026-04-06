"""Volume Spike indicator — confirms move strength via volume.

Port of the original TypeScript VolumeSpikeIndicator.
Signal: current volume > threshold × average volume → confirms price direction.
"""

import pandas as pd


class VolumeSpikeIndicator:
    def __init__(self, period: int = 20, spike_threshold: float = 1.5) -> None:
        self._period = period
        self._threshold = spike_threshold

    @property
    def name(self) -> str:
        return "volume_spike"

    def compute(self, candles: pd.DataFrame) -> pd.Series:
        """Compute volume ratio (current / rolling average)."""
        vol = candles["volume"].astype(float)
        avg_vol = vol.rolling(window=self._period).mean().shift(1)
        ratio = vol / avg_vol.replace(0, float("nan"))
        ratio.name = self.name
        return ratio

    def get_signal(self, candles: pd.DataFrame) -> float:
        """Return signal: +1 if volume spike confirms bullish candle,
        -1 if confirms bearish, 0 otherwise."""
        if len(candles) < self._period + 1:
            return 0.0

        ratio = self.compute(candles)
        if ratio.dropna().empty:
            return 0.0

        last_ratio = ratio.iloc[-1]
        if pd.isna(last_ratio) or last_ratio < self._threshold:
            return 0.0

        # Confirm price direction of current candle
        last = candles.iloc[-1]
        if last["close"] > last["open"]:
            return 1.0
        elif last["close"] < last["open"]:
            return -1.0
        return 0.0
