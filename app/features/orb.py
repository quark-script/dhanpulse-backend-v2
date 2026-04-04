"""Opening Range Breakout (ORB) features.

Computes opening range high/low/width for 5, 15, and 30-minute windows
after market open (9:15 AM IST), then measures each candle's distance
from the range boundaries and breakout status.
"""

import pandas as pd

from app.core.constants import IST, MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE

RANGE_MINUTES = [5, 15, 30]

COLUMNS: list[str] = []
for _m in RANGE_MINUTES:
    COLUMNS.extend([
        f"orb_{_m}_high",
        f"orb_{_m}_low",
        f"orb_{_m}_width_pct",
        f"orb_{_m}_dist_high_pct",
        f"orb_{_m}_dist_low_pct",
        f"orb_{_m}_breakout",
    ])


class OpeningRangeFeatures:
    @property
    def name(self) -> str:
        return "orb"

    @property
    def columns(self) -> list[str]:
        return COLUMNS

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=candles.index)

        if "timestamp" not in candles.columns or candles.empty:
            for col in COLUMNS:
                result[col] = float("nan")
            return result

        ts = pd.to_datetime(candles["timestamp"])
        # Ensure timezone-aware
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(IST)
        else:
            ts = ts.dt.tz_convert(IST)

        # Group by trading date
        dates = ts.dt.date
        for rm in RANGE_MINUTES:
            highs = pd.Series(float("nan"), index=candles.index)
            lows = pd.Series(float("nan"), index=candles.index)
            widths = pd.Series(float("nan"), index=candles.index)
            dist_high = pd.Series(float("nan"), index=candles.index)
            dist_low = pd.Series(float("nan"), index=candles.index)
            breakout = pd.Series(0.0, index=candles.index)

            for date, group_idx in dates.groupby(dates).groups.items():
                group = candles.loc[group_idx]
                group_ts = ts.loc[group_idx]

                market_open = group_ts.iloc[0].replace(
                    hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MINUTE, second=0
                )
                range_end = market_open + pd.Timedelta(minutes=rm)

                range_mask = group_ts < range_end
                range_candles = group.loc[range_mask.values]

                if range_candles.empty:
                    continue

                or_high = float(range_candles["high"].max())
                or_low = float(range_candles["low"].min())
                or_mid = (or_high + or_low) / 2
                or_width = (
                    (or_high - or_low) / or_mid * 100 if or_mid > 0 else 0
                )

                for idx in group_idx:
                    highs.loc[idx] = or_high
                    lows.loc[idx] = or_low
                    widths.loc[idx] = or_width

                    close = candles.loc[idx, "close"]
                    if or_high > 0:
                        dist_high.loc[idx] = (close - or_high) / or_high * 100
                    if or_low > 0:
                        dist_low.loc[idx] = (close - or_low) / or_low * 100

                    if close > or_high:
                        breakout.loc[idx] = 1.0
                    elif close < or_low:
                        breakout.loc[idx] = -1.0

            result[f"orb_{rm}_high"] = highs
            result[f"orb_{rm}_low"] = lows
            result[f"orb_{rm}_width_pct"] = widths
            result[f"orb_{rm}_dist_high_pct"] = dist_high
            result[f"orb_{rm}_dist_low_pct"] = dist_low
            result[f"orb_{rm}_breakout"] = breakout

        return result
