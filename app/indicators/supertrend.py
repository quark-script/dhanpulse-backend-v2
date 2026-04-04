"""Supertrend indicator."""

import pandas as pd
import pandas_ta as ta


class SupertrendIndicator:
    def __init__(self, period: int = 10, multiplier: float = 3.0) -> None:
        self._period = period
        self._multiplier = multiplier

    @property
    def name(self) -> str:
        return "supertrend"

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = ta.supertrend(
            candles["high"],
            candles["low"],
            candles["close"],
            length=self._period,
            multiplier=self._multiplier,
        )
        if result is None:
            return pd.DataFrame(
                columns=["supertrend", "supertrend_dir"], dtype=float
            )
        cols = list(result.columns)
        # pandas-ta returns: SUPERT_period_mult, SUPERTd_period_mult,
        #                     SUPERTl_period_mult, SUPERTs_period_mult
        return pd.DataFrame(
            {
                "supertrend": result.iloc[:, 0],
                "supertrend_dir": result.iloc[:, 1],
            }
        )

    def get_signal(self, candles: pd.DataFrame) -> float:
        df = self.compute(candles).dropna()
        if df.empty:
            return 0.0
        direction = df["supertrend_dir"].iloc[-1]
        return 1.0 if direction == 1 else -1.0
