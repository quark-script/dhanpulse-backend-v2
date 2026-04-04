"""Stochastic Oscillator indicator."""

import pandas as pd
import pandas_ta as ta


class StochasticIndicator:
    def __init__(self, k: int = 14, d: int = 3) -> None:
        self._k = k
        self._d = d

    @property
    def name(self) -> str:
        return "stochastic"

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = ta.stoch(
            candles["high"], candles["low"], candles["close"],
            k=self._k, d=self._d,
        )
        if result is None:
            return pd.DataFrame(
                columns=["stoch_k", "stoch_d"], dtype=float
            )
        # pandas-ta returns: STOCHk, STOCHd, STOCHh — we take k and d
        return pd.DataFrame(
            {
                "stoch_k": result.iloc[:, 0],
                "stoch_d": result.iloc[:, 1],
            }
        )

    def get_signal(self, candles: pd.DataFrame) -> float:
        df = self.compute(candles).dropna()
        if df.empty:
            return 0.0
        k = df["stoch_k"].iloc[-1]
        if k < 20:
            return min(1.0, (20 - k) / 20)
        if k > 80:
            return max(-1.0, (80 - k) / 20)
        return 0.0
