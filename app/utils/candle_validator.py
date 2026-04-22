"""OHLCV candle validation — reject bad data before storing."""

import math

from app.domain.candle import OHLCVData


def _lt(a: float, b: float) -> bool:
    # rel_tol covers large index values; abs_tol of 1 paisa covers equity ticks.
    return a < b and not math.isclose(a, b, rel_tol=1e-6, abs_tol=0.01)


def _gt(a: float, b: float) -> bool:
    return a > b and not math.isclose(a, b, rel_tol=1e-6, abs_tol=0.01)


def validate_candle(candle: OHLCVData) -> list[str]:
    """Validate a single candle. Returns list of error messages (empty = valid)."""
    errors: list[str] = []

    # OHLC relationship checks (tolerant of float32/float64 roundoff from provider)
    if _lt(candle.high, candle.low):
        errors.append(f"high ({candle.high}) < low ({candle.low})")
    if _lt(candle.high, candle.open):
        errors.append(f"high ({candle.high}) < open ({candle.open})")
    if _lt(candle.high, candle.close):
        errors.append(f"high ({candle.high}) < close ({candle.close})")
    if _gt(candle.low, candle.open):
        errors.append(f"low ({candle.low}) > open ({candle.open})")
    if _gt(candle.low, candle.close):
        errors.append(f"low ({candle.low}) > close ({candle.close})")

    # Non-negative checks
    if candle.volume < 0:
        errors.append(f"negative volume ({candle.volume})")
    if candle.open <= 0 or candle.close <= 0:
        errors.append("zero or negative price")

    return errors


def validate_candles(candles: list[OHLCVData]) -> tuple[list[OHLCVData], list[str]]:
    """Validate a list of candles. Returns (valid_candles, all_errors)."""
    valid: list[OHLCVData] = []
    all_errors: list[str] = []

    for candle in candles:
        errors = validate_candle(candle)
        if errors:
            all_errors.extend(
                f"{candle.timestamp}: {e}" for e in errors
            )
        else:
            valid.append(candle)

    return valid, all_errors
