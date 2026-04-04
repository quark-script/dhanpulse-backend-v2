"""Time-of-day features — session segment, expiry flags, etc."""

import calendar

import pandas as pd

from app.core.constants import IST, MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE

COLUMNS = [
    "minutes_since_open",
    "session_segment",
    "day_of_week",
    "is_expiry_day",
    "is_monthly_expiry",
]


class TimeFeatures:
    @property
    def name(self) -> str:
        return "time_features"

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
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(IST)
        else:
            ts = ts.dt.tz_convert(IST)

        # Minutes since market open (9:15 AM)
        market_open_minutes = MARKET_OPEN_HOUR * 60 + MARKET_OPEN_MINUTE
        current_minutes = ts.dt.hour * 60 + ts.dt.minute
        result["minutes_since_open"] = (
            current_minutes - market_open_minutes
        ).clip(lower=0)

        # Session segment (0-5):
        # 0: pre-open noise (9:15-9:30, 0-15 min)
        # 1: morning (9:30-11:00, 15-105 min)
        # 2: midday (11:00-13:00, 105-225 min)
        # 3: afternoon (13:00-14:30, 225-315 min)
        # 4: closing noise (14:30-15:30, 315-375 min)
        mins = result["minutes_since_open"]
        result["session_segment"] = pd.cut(
            mins,
            bins=[-1, 15, 105, 225, 315, 9999],
            labels=[0, 1, 2, 3, 4],
        ).astype(float)

        # Day of week (0=Monday, 4=Friday)
        result["day_of_week"] = ts.dt.dayofweek.astype(float)

        # Is expiry day (Thursday = weekday 3)
        result["is_expiry_day"] = (ts.dt.dayofweek == 3).astype(float)

        # Is monthly expiry (last Thursday of the month)
        result["is_monthly_expiry"] = ts.apply(
            lambda t: _is_last_thursday(t)
        ).astype(float)

        return result


def _is_last_thursday(dt: pd.Timestamp) -> bool:
    """Check if a date is the last Thursday of its month."""
    if dt.dayofweek != 3:  # Not a Thursday
        return False
    _, last_day = calendar.monthrange(dt.year, dt.month)
    # Check if there's no more Thursday in this month
    return dt.day + 7 > last_day
