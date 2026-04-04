"""EMA Crossover indicator."""

import pandas as pd
import pandas_ta as ta


class EMACrossover:
    def __init__(self, fast: int = 9, slow: int = 21) -> None:
        self._fast = fast
        self._slow = slow

    @property
    def name(self) -> str:
        return f"ema_{self._fast}_{self._slow}"

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        ema_fast = ta.ema(candles["close"], length=self._fast)
        ema_slow = ta.ema(candles["close"], length=self._slow)
        if ema_fast is None or ema_slow is None:
            return pd.DataFrame(
                {
                    f"ema_{self._fast}": pd.Series(dtype=float),
                    f"ema_{self._slow}": pd.Series(dtype=float),
                },
                index=candles.index,
            )
        return pd.DataFrame(
            {
                f"ema_{self._fast}": ema_fast,
                f"ema_{self._slow}": ema_slow,
            }
        )

    def get_signal(self, candles: pd.DataFrame) -> float:
        df = self.compute(candles).dropna()
        if df.empty:
            return 0.0
        last = df.iloc[-1]
        fast_val = last[f"ema_{self._fast}"]
        slow_val = last[f"ema_{self._slow}"]
        if slow_val == 0:
            return 0.0
        spread = (fast_val - slow_val) / slow_val * 100
        return max(-1.0, min(1.0, spread * 10))
