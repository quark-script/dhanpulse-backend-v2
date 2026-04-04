"""Market context features — VIX level, NIFTY direction.

These features require enriched DataFrames with additional columns:
- vix_close: India VIX closing value
- nifty_close: NIFTY 50 closing price

If these columns are absent, features are filled with NaN (graceful degradation).
"""

import pandas as pd

COLUMNS = [
    "vix_level",
    "nifty_return_pct",
    "nifty_above_vwap",
]


class ContextFeatures:
    @property
    def name(self) -> str:
        return "context"

    @property
    def columns(self) -> list[str]:
        return COLUMNS

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=candles.index)

        # VIX level encoded: 0=LOW(<13), 1=NORMAL(13-20), 2=HIGH(20-25), 3=EXTREME(>25)
        if "vix_close" in candles.columns:
            vix = candles["vix_close"]
            result["vix_level"] = pd.cut(
                vix,
                bins=[-1, 13, 20, 25, 9999],
                labels=[0, 1, 2, 3],
            ).astype(float)
        else:
            result["vix_level"] = float("nan")

        # NIFTY return %
        if "nifty_close" in candles.columns:
            nifty = candles["nifty_close"]
            result["nifty_return_pct"] = nifty.pct_change() * 100
        else:
            result["nifty_return_pct"] = float("nan")

        # NIFTY above its own VWAP (simplified: above rolling mean)
        if "nifty_close" in candles.columns:
            nifty = candles["nifty_close"]
            nifty_ma = nifty.rolling(20, min_periods=1).mean()
            result["nifty_above_vwap"] = (nifty > nifty_ma).astype(float)
        else:
            result["nifty_above_vwap"] = float("nan")

        return result
