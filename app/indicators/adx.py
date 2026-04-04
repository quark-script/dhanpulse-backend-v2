"""ADX (Average Directional Index) indicator."""

import pandas as pd
import pandas_ta as ta


class ADXIndicator:
    def __init__(self, period: int = 14) -> None:
        self._period = period

    @property
    def name(self) -> str:
        return f"adx_{self._period}"

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = ta.adx(
            candles["high"], candles["low"], candles["close"],
            length=self._period,
        )
        if result is None:
            return pd.DataFrame(
                columns=[f"adx_{self._period}", "di_plus", "di_minus"],
                dtype=float,
            )
        # pandas-ta returns: ADX, ADXR, DMP, DMN — we take ADX, DMP, DMN
        return pd.DataFrame(
            {
                f"adx_{self._period}": result.iloc[:, 0],
                "di_plus": result.iloc[:, 2],
                "di_minus": result.iloc[:, 3],
            }
        )

    def get_signal(self, candles: pd.DataFrame) -> float:
        df = self.compute(candles).dropna()
        if df.empty:
            return 0.0
        last = df.iloc[-1]
        adx = last[f"adx_{self._period}"]
        di_plus = last["di_plus"]
        di_minus = last["di_minus"]
        if adx < 25:
            return 0.0
        return 1.0 if di_plus > di_minus else -1.0
