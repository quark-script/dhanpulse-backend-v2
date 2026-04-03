"""Domain enums used throughout the application."""

from enum import StrEnum


class DirectionType(StrEnum):
    """Matches DB enum: direction_type ('LONG', 'SHORT', 'NO_SIGNAL')."""

    LONG = "LONG"
    SHORT = "SHORT"
    NO_SIGNAL = "NO_SIGNAL"


class ActualDirection(StrEnum):
    """Matches DB enum: actual_direction_type ('UP', 'DOWN', 'FLAT')."""

    UP = "UP"
    DOWN = "DOWN"
    FLAT = "FLAT"


class OutcomeResult(StrEnum):
    CORRECT = "CORRECT"
    INCORRECT = "INCORRECT"
    NEUTRAL = "NEUTRAL"


class VIXLevel(StrEnum):
    LOW = "LOW"  # < 13
    NORMAL = "NORMAL"  # 13-20
    HIGH = "HIGH"  # 20-25
    EXTREME = "EXTREME"  # > 25


class Interval(StrEnum):
    MIN_1 = "1"
    MIN_5 = "5"
    MIN_15 = "15"
    MIN_25 = "25"
    MIN_60 = "60"
    DAILY = "D"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL = "SL"
    SL_M = "SL_M"


class OrderStatus(StrEnum):
    PENDING = "PENDING"
    PLACED = "PLACED"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class ExecutionMode(StrEnum):
    PAPER = "paper"
    LIVE = "live"


class StrategyId(StrEnum):
    INDICATOR_BLEND = "indicator_blend"
    ORB = "orb"
    TREND_FOLLOWING = "trend_following"
    MEAN_REVERSION = "mean_reversion"
