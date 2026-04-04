"""Volatility features — ATR, intraday range, realized volatility."""

import numpy as np
import pandas as pd

from app.indicators.atr import ATRIndicator

COLUMNS = [
    "atr_14",
    "atr_pct",
    "intraday_range_pct",
    "realized_vol_20",
]


class VolatilityFeatures:
    def __init__(self) -> None:
        self._atr = ATRIndicator(period=14)

    @property
    def name(self) -> str:
        return "volatility"

    @property
    def columns(self) -> list[str]:
        return COLUMNS

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=candles.index)

        # ATR
        atr = self._atr.compute(candles)
        result["atr_14"] = atr

        # ATR as % of close
        result["atr_pct"] = atr / candles["close"] * 100

        # Intraday range: (high - low) / open * 100
        result["intraday_range_pct"] = (
            (candles["high"] - candles["low"])
            / candles["open"].replace(0, float("nan"))
            * 100
        )

        # Realized volatility: 20-period rolling std of log returns
        log_returns = np.log(
            candles["close"] / candles["close"].shift(1)
        )
        result["realized_vol_20"] = (
            log_returns.rolling(20, min_periods=2).std() * 100
        )

        return result
