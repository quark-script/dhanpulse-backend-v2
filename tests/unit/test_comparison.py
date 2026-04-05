"""Tests for the strategy comparison framework."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.backtesting.comparison import (
    ComparisonResult,
    StrategyComparator,
    build_default_catalog,
)
from app.indicators.registry import get_default_registry
from app.strategies.catalog import StrategyCatalog
from app.strategies.orb import ORBStrategy
from app.strategies.trend_following import TrendFollowingStrategy
from app.strategies.mean_reversion import MeanReversionStrategy
from app.strategies.indicator_blend import IndicatorBlendStrategy


def _make_candles(n: int = 60, drift: float = 0.2) -> pd.DataFrame:
    np.random.seed(42)
    start = datetime(2026, 4, 1, 9, 15)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    close = np.cumsum(np.random.randn(n) * 0.3 + drift) + 100
    high = close + np.abs(np.random.randn(n) * 0.2)
    low = close - np.abs(np.random.randn(n) * 0.2)
    open_ = close + np.random.randn(n) * 0.1
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    volume = np.random.randint(5000, 30000, n)
    return pd.DataFrame({
        "timestamp": timestamps, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })


class TestBuildDefaultCatalog:
    def test_all_strategies_registered(self):
        catalog = build_default_catalog()
        ids = catalog.list_ids()
        assert "orb" in ids
        assert "trend_following" in ids
        assert "mean_reversion" in ids
        assert "indicator_blend" in ids
        assert len(catalog) == 4

    def test_custom_registry(self):
        reg = get_default_registry()
        catalog = build_default_catalog(registry=reg)
        assert len(catalog) == 4


class TestStrategyComparator:
    def test_compare_all_strategies(self):
        catalog = build_default_catalog()
        comparator = StrategyComparator(catalog, quantity=100)
        candles = _make_candles(n=60)
        result = comparator.compare(candles, symbol="TEST")

        assert len(result.rows) == 4
        assert len(result.metrics_by_strategy) == 4

        # Each strategy should have metrics
        for row in result.rows:
            assert row.total_trades >= 0
            assert 0 <= row.win_rate <= 100
            assert row.strategy_id in result.metrics_by_strategy

    def test_comparison_sorted_by_expectancy(self):
        catalog = build_default_catalog()
        comparator = StrategyComparator(catalog, quantity=100)
        candles = _make_candles(n=60)
        result = comparator.compare(candles)

        expectations = [r.expectancy for r in result.rows]
        assert expectations == sorted(expectations, reverse=True)

    def test_to_dataframe(self):
        catalog = build_default_catalog()
        comparator = StrategyComparator(catalog)
        candles = _make_candles(n=60)
        result = comparator.compare(candles)

        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4
        assert "Strategy" in df.columns
        assert "Win Rate %" in df.columns
        assert "Expectancy %" in df.columns
        assert "+EV" in df.columns

    def test_summary_string(self):
        catalog = build_default_catalog()
        comparator = StrategyComparator(catalog)
        candles = _make_candles(n=60)
        result = comparator.compare(candles)

        summary = result.summary()
        assert isinstance(summary, str)
        assert "Strategy" in summary

    def test_positive_expectancy_list(self):
        catalog = build_default_catalog()
        comparator = StrategyComparator(catalog)
        candles = _make_candles(n=60)
        result = comparator.compare(candles)

        pos_ev = result.strategies_with_positive_expectancy
        assert isinstance(pos_ev, list)
        # All entries should be valid strategy IDs
        for sid in pos_ev:
            assert sid in [r.strategy_id for r in result.rows]


class TestComparisonResult:
    def test_empty_result(self):
        result = ComparisonResult()
        assert result.to_dataframe().empty
        assert result.summary() == "No comparison data."
        assert result.strategies_with_positive_expectancy == []

    def test_two_strategy_comparison(self):
        registry = get_default_registry()
        catalog = StrategyCatalog()
        catalog.register(ORBStrategy(indicator_registry=registry, use_vwap_filter=False))
        catalog.register(TrendFollowingStrategy(
            indicator_registry=registry, adx_threshold=0, min_confirmations=1,
        ))

        comparator = StrategyComparator(catalog, quantity=50)
        candles = _make_candles(n=50)
        result = comparator.compare(candles, symbol="INFY")

        assert len(result.rows) == 2
        df = result.to_dataframe()
        assert len(df) == 2
