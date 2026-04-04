"""VWAP-relative features — distance, ATR-normalized distance, time above."""

import pandas as pd

from app.indicators.atr import ATRIndicator
from app.indicators.vwap import VWAPIndicator

COLUMNS = [
    "vwap_dist_pct",
    "vwap_dist_atr",
    "time_above_vwap_pct",
]


class VWAPFeatures:
    def __init__(self) -> None:
        self._vwap = VWAPIndicator()
        self._atr = ATRIndicator(period=14)

    @property
    def name(self) -> str:
        return "vwap_features"

    @property
    def columns(self) -> list[str]:
        return COLUMNS

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=candles.index)

        vwap = self._vwap.compute(candles).values
        atr = self._atr.compute(candles).values
        close = candles["close"].values

        # Distance from VWAP as % of close
        with_nan = close.copy().astype(float)
        with_nan[with_nan == 0] = float("nan")
        result["vwap_dist_pct"] = (close - vwap) / with_nan * 100

        # Distance from VWAP normalized by ATR
        atr_safe = atr.copy().astype(float)
        atr_safe[atr_safe == 0] = float("nan")
        result["vwap_dist_atr"] = (close - vwap) / atr_safe

        # Rolling % of candles where close > VWAP (20-period window)
        above = pd.Series((close > vwap).astype(float), index=candles.index)
        result["time_above_vwap_pct"] = above.rolling(20, min_periods=1).mean()

        return result
