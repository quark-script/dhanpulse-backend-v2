"""ATR (Average True Range) indicator — volatility measure, no directional signal."""

import pandas as pd
import pandas_ta as ta


class ATRIndicator:
    def __init__(self, period: int = 14) -> None:
        self._period = period

    @property
    def name(self) -> str:
        return f"atr_{self._period}"

    def compute(self, candles: pd.DataFrame) -> pd.Series:
        result = ta.atr(
            candles["high"], candles["low"], candles["close"],
            length=self._period,
        )
        if result is None:
            return pd.Series(dtype=float, name=self.name)
        result.name = self.name
        return result

    def get_signal(self, candles: pd.DataFrame) -> float:
        return 0.0
