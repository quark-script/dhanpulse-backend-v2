"""OHLCV candle validation — reject bad data before storing."""

from app.domain.candle import OHLCVData


def validate_candle(candle: OHLCVData) -> list[str]:
    """Validate a single candle. Returns list of error messages (empty = valid)."""
    errors: list[str] = []

    # OHLC relationship checks
    if candle.high < candle.low:
        errors.append(f"high ({candle.high}) < low ({candle.low})")
    if candle.high < candle.open:
        errors.append(f"high ({candle.high}) < open ({candle.open})")
    if candle.high < candle.close:
        errors.append(f"high ({candle.high}) < close ({candle.close})")
    if candle.low > candle.open:
        errors.append(f"low ({candle.low}) > open ({candle.open})")
    if candle.low > candle.close:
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
