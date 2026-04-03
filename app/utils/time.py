"""Time utilities for IST conversion and market hours."""

from datetime import datetime, time

from app.core.constants import (
    IST,
    MARKET_CLOSE_HOUR,
    MARKET_CLOSE_MINUTE,
    MARKET_OPEN_HOUR,
    MARKET_OPEN_MINUTE,
    SQUARE_OFF_HOUR,
    SQUARE_OFF_MINUTE,
)


def now_ist() -> datetime:
    return datetime.now(IST)


def is_market_open(dt: datetime | None = None) -> bool:
    """Check if the given time is within NSE market hours (Mon-Fri, 9:15-15:30)."""
    dt = dt or now_ist()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)

    # Weekday check (Mon=0, Sun=6)
    if dt.weekday() >= 5:
        return False

    market_open = time(MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE)
    market_close = time(MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE)
    current_time = dt.time()

    return market_open <= current_time <= market_close


def should_square_off(dt: datetime | None = None) -> bool:
    """Check if it's time to square off intraday positions (>= 3:15 PM)."""
    dt = dt or now_ist()
    square_off = time(SQUARE_OFF_HOUR, SQUARE_OFF_MINUTE)
    return dt.time() >= square_off
