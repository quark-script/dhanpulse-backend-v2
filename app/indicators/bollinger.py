"""Bollinger Bands indicator."""

import pandas as pd
import pandas_ta as ta


class BollingerBands:
    def __init__(self, period: int = 20, std: float = 2.0) -> None:
        self._period = period
        self._std = std

    @property
    def name(self) -> str:
        return "bollinger"

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = ta.bbands(
            candles["close"], length=self._period, std=self._std
        )
        if result is None:
            return pd.DataFrame(
                columns=["bb_lower", "bb_mid", "bb_upper", "bb_width", "bb_pct"],
                dtype=float,
            )
        # pandas-ta returns: BBL, BBM, BBU, BBB (bandwidth), BBP (%B)
        result.columns = ["bb_lower", "bb_mid", "bb_upper", "bb_width", "bb_pct"]
        return result

    def get_signal(self, candles: pd.DataFrame) -> float:
        df = self.compute(candles).dropna()
        if df.empty:
            return 0.0
        pct_b = df["bb_pct"].iloc[-1]
        if pct_b < 0.2:
            return min(1.0, (0.2 - pct_b) / 0.2)
        if pct_b > 0.8:
            return max(-1.0, (0.8 - pct_b) / 0.2)
        return 0.0
