"""Cross-sectional features — relative strength vs sector and index.

These features compare a stock's performance against its peers.
Requires a multi-stock DataFrame with a 'stock_id' column, or
enriched columns like 'sector_return_pct' and 'index_return_pct'.

If the required columns are absent, features are filled with NaN.
"""

import pandas as pd

COLUMNS = [
    "return_5",
    "rs_vs_index",
    "rs_vs_sector",
    "momentum_rank",
    "volume_rank",
]


class CrossSectionalFeatures:
    def __init__(self, lookback: int = 5) -> None:
        self._lookback = lookback

    @property
    def name(self) -> str:
        return "cross_sectional"

    @property
    def columns(self) -> list[str]:
        return COLUMNS

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=candles.index)

        # Stock's own N-period return
        close = candles["close"]
        result["return_5"] = close.pct_change(self._lookback) * 100

        # Relative strength vs index (NIFTY)
        if "index_return_pct" in candles.columns:
            result["rs_vs_index"] = result["return_5"] - candles["index_return_pct"]
        elif "nifty_close" in candles.columns:
            nifty_ret = candles["nifty_close"].pct_change(self._lookback) * 100
            result["rs_vs_index"] = result["return_5"] - nifty_ret
        else:
            result["rs_vs_index"] = float("nan")

        # Relative strength vs sector
        if "sector_return_pct" in candles.columns:
            result["rs_vs_sector"] = (
                result["return_5"] - candles["sector_return_pct"]
            )
        else:
            result["rs_vs_sector"] = float("nan")

        # Momentum rank within rolling window (percentile of return)
        result["momentum_rank"] = (
            result["return_5"]
            .rolling(20, min_periods=1)
            .rank(pct=True)
        )

        # Volume rank within rolling window
        vol = candles["volume"].astype(float)
        result["volume_rank"] = vol.rolling(20, min_periods=1).rank(pct=True)

        return result
