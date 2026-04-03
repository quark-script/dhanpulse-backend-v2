"""Tests for candle validation."""

from datetime import datetime

from app.domain.candle import OHLCVData
from app.utils.candle_validator import validate_candle, validate_candles


def _candle(**overrides) -> OHLCVData:
    defaults = {
        "timestamp": datetime(2026, 4, 3, 10, 0),
        "open": 100.0,
        "high": 102.0,
        "low": 98.0,
        "close": 101.0,
        "volume": 10000,
    }
    defaults.update(overrides)
    return OHLCVData(**defaults)


class TestValidateCandle:
    def test_valid_candle(self):
        errors = validate_candle(_candle())
        assert errors == []

    def test_high_less_than_low(self):
        errors = validate_candle(_candle(high=97.0, low=98.0))
        assert len(errors) >= 1
        assert any("high" in e and "low" in e for e in errors)

    def test_high_less_than_open(self):
        errors = validate_candle(_candle(high=99.0, open=100.0, low=98.0))
        assert any("high" in e and "open" in e for e in errors)

    def test_low_greater_than_close(self):
        errors = validate_candle(_candle(low=102.0, close=101.0, high=103.0, open=102.5))
        assert any("low" in e and "close" in e for e in errors)

    def test_negative_volume(self):
        errors = validate_candle(_candle(volume=-1))
        assert any("volume" in e for e in errors)

    def test_zero_price(self):
        errors = validate_candle(_candle(open=0))
        assert any("zero" in e for e in errors)


class TestValidateCandles:
    def test_filters_invalid(self):
        candles = [
            _candle(),
            _candle(high=50.0, low=98.0),  # invalid
            _candle(close=101.5),
        ]
        valid, errors = validate_candles(candles)
        assert len(valid) == 2
        assert len(errors) > 0
