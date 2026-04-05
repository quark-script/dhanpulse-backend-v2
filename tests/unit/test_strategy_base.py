"""Tests for strategy base class, protocol, and catalog."""

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from app.domain.enums import DirectionType, Interval, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig, StrategyResult
from app.indicators.registry import get_default_registry
from app.strategies.base import BaseStrategy
from app.strategies.catalog import StrategyCatalog


# ── Test fixtures ────────────────────────────────────────────────────


def _make_candles(n: int = 50) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    np.random.seed(42)
    close = np.cumsum(np.random.randn(n) * 0.5) + 100
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(1000, 50000, n)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


class DummyStrategy(BaseStrategy):
    """Minimal concrete strategy for testing BaseStrategy."""

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name="Dummy ORB",
            description="Test strategy",
            warmup_candles=10,
            default_stop_pct=0.5,
            default_target_pct=1.0,
        )

    @property
    def required_indicators(self) -> list[str]:
        return ["vwap"]

    def _generate(self, candles, indicators, features):
        last = candles.iloc[-1]
        return [
            Signal(
                stock_id="TEST001",
                symbol="TEST",
                direction=DirectionType.LONG,
                strategy_id=StrategyId.ORB,
                entry_price=last["close"],
                conviction=5.0,
            )
        ]


class EmptyStrategy(BaseStrategy):
    """Strategy that never generates signals."""

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.TREND_FOLLOWING,
            display_name="Empty",
            warmup_candles=5,
        )

    def _generate(self, candles, indicators, features):
        return []


class LongOnlyStrategy(BaseStrategy):
    """Strategy that only allows LONG direction."""

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.MEAN_REVERSION,
            display_name="Long Only",
            warmup_candles=5,
            allowed_directions=[DirectionType.LONG],
        )

    def _generate(self, candles, indicators, features):
        last = candles.iloc[-1]
        return [
            Signal(
                stock_id="TEST001",
                symbol="TEST",
                direction=DirectionType.LONG,
                strategy_id=StrategyId.MEAN_REVERSION,
                entry_price=last["close"],
                conviction=3.0,
            ),
            Signal(
                stock_id="TEST001",
                symbol="TEST",
                direction=DirectionType.SHORT,
                strategy_id=StrategyId.MEAN_REVERSION,
                entry_price=last["close"],
                conviction=-3.0,
            ),
        ]


# ── StrategyConfig tests ────────────────────────────────────────────


class TestStrategyConfig:
    def test_defaults(self):
        cfg = StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name="ORB",
        )
        assert cfg.interval == Interval.MIN_5
        assert cfg.warmup_candles == 30
        assert cfg.earliest_entry == time(9, 30)
        assert cfg.latest_entry == time(15, 0)
        assert cfg.force_exit_time == time(15, 15)
        assert DirectionType.LONG in cfg.allowed_directions
        assert DirectionType.SHORT in cfg.allowed_directions

    def test_custom_parameters(self):
        cfg = StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name="ORB",
            parameters={"range_minutes": 15, "volume_factor": 1.5},
        )
        assert cfg.parameters["range_minutes"] == 15
        assert cfg.parameters["volume_factor"] == 1.5

    def test_warmup_must_be_positive(self):
        with pytest.raises(ValueError):
            StrategyConfig(
                strategy_id=StrategyId.ORB,
                display_name="ORB",
                warmup_candles=0,
            )


# ── BaseStrategy tests ──────────────────────────────────────────────


class TestBaseStrategy:
    def test_protocol_properties(self):
        s = DummyStrategy()
        assert s.strategy_id == "orb"
        assert s.config.display_name == "Dummy ORB"
        assert s.required_indicators == ["vwap"]
        assert s.required_features == []

    def test_validate_candles_passes(self):
        s = DummyStrategy()
        candles = _make_candles(50)
        assert s.validate_candles(candles) is True

    def test_validate_candles_empty(self):
        s = DummyStrategy()
        assert s.validate_candles(pd.DataFrame()) is False

    def test_validate_candles_insufficient_warmup(self):
        s = DummyStrategy()
        candles = _make_candles(5)  # needs 10
        assert s.validate_candles(candles) is False

    def test_validate_candles_missing_columns(self):
        s = DummyStrategy()
        candles = pd.DataFrame({"open": [1], "high": [2], "low": [0.5]})
        assert s.validate_candles(candles) is False

    def test_generate_signals_returns_list(self):
        registry = get_default_registry()
        s = DummyStrategy(indicator_registry=registry)
        candles = _make_candles(50)
        signals = s.generate_signals(candles)
        assert len(signals) == 1
        assert signals[0].direction == DirectionType.LONG

    def test_generate_signals_without_registry(self):
        s = DummyStrategy()
        candles = _make_candles(50)
        signals = s.generate_signals(candles)
        assert len(signals) == 1

    def test_run_returns_strategy_result(self):
        s = DummyStrategy()
        candles = _make_candles(50)
        result = s.run(candles, symbol="RELIANCE", stock_id="RELI01")
        assert isinstance(result, StrategyResult)
        assert result.strategy_id == StrategyId.ORB
        assert result.signals_generated == 1
        assert result.stocks_analyzed == 1
        # Signal already has symbol/stock_id from _generate, so run() doesn't overwrite
        assert result.signals[0].symbol == "TEST"
        assert result.signals[0].stock_id == "TEST001"

    def test_empty_strategy_returns_no_signals(self):
        s = EmptyStrategy()
        candles = _make_candles(50)
        result = s.run(candles)
        assert result.signals_generated == 0
        assert result.signals == []

    def test_direction_filtering(self):
        s = LongOnlyStrategy()
        candles = _make_candles(50)
        signals = s.generate_signals(candles)
        assert all(sig.direction == DirectionType.LONG for sig in signals)
        assert len(signals) == 1  # SHORT filtered out

    def test_is_within_trading_hours(self):
        s = DummyStrategy()
        assert s.is_within_trading_hours(time(10, 0)) is True
        assert s.is_within_trading_hours(time(9, 15)) is False  # before 9:30
        assert s.is_within_trading_hours(time(15, 30)) is False  # after 15:00

    def test_apply_default_stops_long(self):
        s = DummyStrategy()
        sig = Signal(
            stock_id="T", symbol="T",
            direction=DirectionType.LONG,
            strategy_id=StrategyId.ORB,
            entry_price=100.0,
        )
        sig = s._apply_default_stops(sig, 100.0)
        assert sig.stop_loss == pytest.approx(99.5)  # 100 * (1 - 0.5/100)
        assert sig.target_price == pytest.approx(101.0)  # 100 * (1 + 1.0/100)

    def test_apply_default_stops_short(self):
        s = DummyStrategy()
        sig = Signal(
            stock_id="T", symbol="T",
            direction=DirectionType.SHORT,
            strategy_id=StrategyId.ORB,
            entry_price=100.0,
        )
        sig = s._apply_default_stops(sig, 100.0)
        assert sig.stop_loss == pytest.approx(100.5)
        assert sig.target_price == pytest.approx(99.0)


# ── StrategyCatalog tests ───────────────────────────────────────────


class TestStrategyCatalog:
    def test_register_and_get(self):
        catalog = StrategyCatalog()
        s = DummyStrategy()
        catalog.register(s)
        assert "orb" in catalog
        assert catalog.get("orb") is s

    def test_get_unknown_raises(self):
        catalog = StrategyCatalog()
        with pytest.raises(KeyError, match="not registered"):
            catalog.get("nonexistent")

    def test_list_ids(self):
        catalog = StrategyCatalog()
        catalog.register(DummyStrategy())
        catalog.register(EmptyStrategy())
        ids = catalog.list_ids()
        assert "orb" in ids
        assert "trend_following" in ids

    def test_list_configs(self):
        catalog = StrategyCatalog()
        catalog.register(DummyStrategy())
        configs = catalog.list_configs()
        assert len(configs) == 1
        assert configs[0].strategy_id == StrategyId.ORB

    def test_run_one(self):
        catalog = StrategyCatalog()
        catalog.register(DummyStrategy())
        result = catalog.run_one("orb", _make_candles(50), symbol="TEST")
        assert result.strategy_id == StrategyId.ORB
        assert result.signals_generated == 1

    def test_run_one_with_enum(self):
        catalog = StrategyCatalog()
        catalog.register(DummyStrategy())
        result = catalog.run_one(StrategyId.ORB, _make_candles(50))
        assert result.signals_generated == 1

    def test_run_all(self):
        catalog = StrategyCatalog()
        catalog.register(DummyStrategy())
        catalog.register(EmptyStrategy())
        results = catalog.run_all(_make_candles(50))
        assert len(results) == 2
        total_signals = sum(r.signals_generated for r in results)
        assert total_signals == 1  # dummy=1, empty=0

    def test_len_and_contains(self):
        catalog = StrategyCatalog()
        assert len(catalog) == 0
        catalog.register(DummyStrategy())
        assert len(catalog) == 1
        assert "orb" in catalog
        assert "mean_reversion" not in catalog
