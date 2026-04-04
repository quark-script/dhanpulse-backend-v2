"""VWAP (Volume Weighted Average Price) indicator.

Computed manually to avoid pandas-ta's DatetimeIndex requirement.
VWAP = cumulative(typical_price * volume) / cumulative(volume)
"""

import pandas as pd


class VWAPIndicator:
    @property
    def name(self) -> str:
        return "vwap"

    def compute(self, candles: pd.DataFrame) -> pd.Series:
        typical_price = (candles["high"] + candles["low"] + candles["close"]) / 3
        vol = candles["volume"].astype(float)
        cum_tp_vol = (typical_price * vol).cumsum()
        cum_vol = vol.cumsum().replace(0, float("nan"))
        result = cum_tp_vol / cum_vol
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
