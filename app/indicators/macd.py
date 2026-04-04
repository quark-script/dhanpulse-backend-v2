"""MACD (Moving Average Convergence Divergence) indicator."""

import pandas as pd
import pandas_ta as ta


class MACDIndicator:
    def __init__(
        self, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> None:
        self._fast = fast
        self._slow = slow
        self._signal = signal

    @property
    def name(self) -> str:
        return "macd"

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = ta.macd(
            candles["close"],
            fast=self._fast,
            slow=self._slow,
            signal=self._signal,
        )
        if result is None:
            return pd.DataFrame(
                columns=["macd", "macd_signal", "macd_hist"], dtype=float
            )
        result.columns = ["macd", "macd_hist", "macd_signal"]
        return result

    def get_signal(self, candles: pd.DataFrame) -> float:
        df = self.compute(candles).dropna()
        if df.empty:
            return 0.0
        hist = df["macd_hist"].iloc[-1]
        return 1.0 if hist > 0 else -1.0
