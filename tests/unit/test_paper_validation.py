"""Tests for the PaperTradingValidator — replay-based #36 validation harness."""

from datetime import date, datetime, timedelta

import pandas as pd

from app.backtesting.slippage import NoSlippage
from app.core.constants import IST
from app.domain.enums import DirectionType, Interval, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig
from app.engine.live.comparison import ComparisonReport, SideSummary
from app.engine.live.validation import (
    ConditionBucket,
    PaperTradingValidator,
    ValidationConfig,
    classify_day,
    evaluate_criteria,
)
from app.strategies.base import BaseStrategy

# ── Day classification ──────────────────────────────────────────────────


class TestDayClassification:
    def test_expiry_week_takes_priority(self):
        label = classify_day(
            is_expiry=True,
            range_pct=10.0,  # also volatile, but expiry wins
            volume=1.0,
            volatile_range_pct=2.0,
            low_volume_threshold=100.0,
        )
        assert label == "expiry"

    def test_high_range_is_volatile(self):
        label = classify_day(
            is_expiry=False,
            range_pct=3.0,
            volume=1_000.0,
            volatile_range_pct=2.0,
            low_volume_threshold=100.0,
        )
        assert label == "volatile"

    def test_low_volume_day(self):
        label = classify_day(
            is_expiry=False,
            range_pct=1.0,
            volume=50.0,
            volatile_range_pct=2.0,
            low_volume_threshold=100.0,
        )
        assert label == "low_volume"

    def test_ordinary_day_is_normal(self):
        label = classify_day(
            is_expiry=False,
            range_pct=1.0,
            volume=1_000.0,
            volatile_range_pct=2.0,
            low_volume_threshold=100.0,
        )
        assert label == "normal"


# ── Exit-criteria evaluation ────────────────────────────────────────────


def _comparison(live_pnl: float, bt_pnl: float) -> ComparisonReport:
    live = SideSummary.of(live_pnl, 5, 3)
    bt = SideSummary.of(bt_pnl, 5, 3)
    return ComparisonReport(
        live=live,
        backtest=bt,
        pnl_delta=live_pnl - bt_pnl,
        trade_count_delta=0,
        win_rate_delta=0.0,
    )


def _criterion(results, name):
    return next(r for r in results if r.name == name)


class TestCriteria:
    def test_performance_within_tolerance_passes(self):
        results = evaluate_criteria(
            _comparison(1100.0, 1000.0),
            operational_failures=0,
            rejected_orders=0,
            entry_attempts=5,
            buckets=[],
            config=ValidationConfig(pnl_tolerance_pct=25.0, abs_floor=0.0),
        )
        assert _criterion(results, "performance_within_bounds").passed is True

    def test_performance_outside_tolerance_fails(self):
        results = evaluate_criteria(
            _comparison(2000.0, 1000.0),  # 100% off, tol 25%
            operational_failures=0,
            rejected_orders=0,
            entry_attempts=5,
            buckets=[],
            config=ValidationConfig(pnl_tolerance_pct=25.0, abs_floor=0.0),
        )
        assert _criterion(results, "performance_within_bounds").passed is False

    def test_operational_failure_fails_criterion(self):
        results = evaluate_criteria(
            _comparison(1000.0, 1000.0),
            operational_failures=1,
            rejected_orders=0,
            entry_attempts=5,
            buckets=[],
            config=ValidationConfig(),
        )
        assert _criterion(results, "no_operational_failures").passed is False

    def test_high_reject_rate_fails_criterion(self):
        results = evaluate_criteria(
            _comparison(1000.0, 1000.0),
            operational_failures=0,
            rejected_orders=5,
            entry_attempts=10,  # 50% reject rate
            buckets=[],
            config=ValidationConfig(max_rejected_rate=0.05),
        )
        assert _criterion(results, "no_operational_failures").passed is False

    def test_edge_cases_pass_when_all_buckets_failure_free(self):
        buckets = [
            ConditionBucket("volatile", days=2, trades=4, pnl=10.0, failures=0),
            ConditionBucket("expiry", days=1, trades=1, pnl=-5.0, failures=0),
        ]
        results = evaluate_criteria(
            _comparison(1000.0, 1000.0),
            operational_failures=0,
            rejected_orders=0,
            entry_attempts=5,
            buckets=buckets,
            config=ValidationConfig(),
        )
        assert _criterion(results, "edge_cases_handled").passed is True

    def test_edge_cases_fail_when_a_bucket_has_failures(self):
        buckets = [ConditionBucket("volatile", days=1, trades=1, pnl=0.0, failures=2)]
        results = evaluate_criteria(
            _comparison(1000.0, 1000.0),
            operational_failures=0,
            rejected_orders=0,
            entry_attempts=5,
            buckets=buckets,
            config=ValidationConfig(),
        )
        assert _criterion(results, "edge_cases_handled").passed is False


# ── Integration: replay over synthetic candles ──────────────────────────


class _AlwaysLong(BaseStrategy):
    """Minimal strategy that signals a long on each evaluated bar."""

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name="stub-long",
            warmup_candles=2,
            interval=Interval.MIN_5,
        )

    def _generate(self, candles, indicators, features):
        last = candles.iloc[-1]
        close = float(last["close"])
        return [
            Signal(
                stock_id="1",
                symbol="RELIANCE",
                direction=DirectionType.LONG,
                strategy_id=StrategyId.ORB,
                entry_price=close,
                stop_loss=close * 0.99,
                target_price=close * 1.01,
            )
        ]


def _synthetic_candles(days: int = 3, bars_per_day: int = 12) -> pd.DataFrame:
    rows = []
    start = datetime(2026, 3, 2, 9, 30, tzinfo=IST)  # a Monday
    cum_vol = 0
    for d in range(days):
        day0 = start + timedelta(days=d)
        for b in range(bars_per_day):
            ts = day0 + timedelta(minutes=5 * b)
            base = 100.0 + d + b * 0.1
            cum_vol += 1000
            rows.append(
                {
                    "timestamp": ts,
                    "open": base,
                    "high": base + 0.5,
                    "low": base - 0.5,
                    "close": base + 0.2,
                    "volume": 1000,
                }
            )
    return pd.DataFrame(rows)


class TestValidateIntegration:
    async def test_validate_produces_report_with_three_criteria(self):
        validator = PaperTradingValidator(
            strategy_factory=_AlwaysLong,
            slippage_model=NoSlippage(),
        )
        report = await validator.validate({"RELIANCE": _synthetic_candles()})
        assert len(report.criteria) == 3
        assert report.comparison is not None
        assert report.operational_failures == 0
        assert len(report.buckets) >= 1
        assert isinstance(report.passed, bool)

    async def test_validate_replays_and_records_decisions(self):
        validator = PaperTradingValidator(
            strategy_factory=_AlwaysLong,
            slippage_model=NoSlippage(),
        )
        report = await validator.validate({"RELIANCE": _synthetic_candles()})
        # the replay drove the loop: at least one decision was logged
        assert report.total_decisions > 0

    def test_classify_calendar_buckets_cover_each_day(self):
        validator = PaperTradingValidator(strategy_factory=_AlwaysLong)
        candles = _synthetic_candles(days=3)
        labels = validator.classify_days({"RELIANCE": candles})
        assert len(labels) == 3
        assert all(isinstance(d, date) for d in labels)
