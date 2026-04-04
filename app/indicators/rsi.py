"""RSI (Relative Strength Index) indicator."""

import pandas as pd
import pandas_ta as ta


class RSIIndicator:
    def __init__(self, period: int = 14) -> None:
        self._period = period

    @property
    def name(self) -> str:
        return f"rsi_{self._period}"

    def compute(self, candles: pd.DataFrame) -> pd.Series:
        result = ta.rsi(candles["close"], length=self._period)
        if result is None:
            return pd.Series(dtype=float, name=self.name)
        result.name = self.name
        return result

    def get_signal(self, candles: pd.DataFrame) -> float:
        series = self.compute(candles)
        val = series.dropna().iloc[-1] if not series.dropna().empty else 50.0
        if val < 30:
            return min(1.0, (30 - val) / 20)
        if val > 70:
            return max(-1.0, (70 - val) / 20)
        return 0.0
