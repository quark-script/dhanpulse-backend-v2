"""Paper-trading validation harness (issue #36).

Validates the live execution loop by *replaying* historical candles through it
and comparing the result against the backtest engine over the same data. Because
there is no future tape to trade, "3 months across market conditions" is realised
as a historical replay over a multi-month slice, with days bucketed by condition
(volatile / low-volume / expiry-week / normal) so each regime is exercised.

Each candle is replayed as four synthetic ticks (open, high, low, close) so the
aggregator rebuilds bars and intra-bar stop/target exits fire. The harness then
checks the issue's three exit criteria:

  1. performance_within_bounds — live paper PnL within a tolerance band of the
     backtest PnL (they differ by design: tick ordering and slippage);
  2. no_operational_failures — zero unhandled exceptions during replay and a
     rejected-order rate under threshold;
  3. edge_cases_handled — replay completes failure-free across every condition
     bucket (volatile / low-volume / expiry-week days included).

The pure helpers (`classify_day`, `evaluate_criteria`) carry the validation
logic and are unit-tested directly; `PaperTradingValidator.validate` wires them
to the real ExecutionLoop and BacktestEngine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd
import structlog

from app.backtesting.engine import BacktestEngine, BacktestMetrics
from app.backtesting.position_sizing import FixedQuantitySizer
from app.backtesting.regime import is_expiry_week
from app.backtesting.slippage import NoSlippage
from app.domain.risk import RiskLimits
from app.engine.broker.paper import PaperBroker
from app.engine.live.aggregator import TickAggregator
from app.engine.live.comparison import LiveBacktestComparison
from app.engine.live.decision_log import DecisionAction, DecisionLog
from app.engine.live.loop import ExecutionLoop
from app.services.risk import RiskManager

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import date, datetime

    from app.backtesting.position_sizing import PositionSizer
    from app.backtesting.slippage import SlippageModel
    from app.engine.live.comparison import ComparisonReport
    from app.engine.live.score_filter import ScoreFilter
    from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)

VOLATILE_QUANTILE = 0.75
LOW_VOLUME_QUANTILE = 0.25


@dataclass
class ValidationConfig:
    pnl_tolerance_pct: float = 25.0  # band around backtest PnL
    abs_floor: float = 1_000.0  # absolute slack (Rs) when backtest PnL ~ 0
    max_rejected_rate: float = 0.05  # rejected orders / entry attempts


@dataclass
class ConditionBucket:
    condition: str
    days: int
    trades: int
    pnl: float
    failures: int


@dataclass
class CriterionResult:
    name: str
    passed: bool
    detail: str


@dataclass
class ValidationReport:
    comparison: ComparisonReport
    buckets: list[ConditionBucket]
    operational_failures: int
    rejected_orders: int
    entry_attempts: int
    total_decisions: int
    criteria: list[CriterionResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.criteria)


# ── Pure helpers ────────────────────────────────────────────────────────


def classify_day(
    *,
    is_expiry: bool,
    range_pct: float,
    volume: float,
    volatile_range_pct: float,
    low_volume_threshold: float,
) -> str:
    """Label a trading day. Expiry-week takes priority, then volatility, then
    low volume, else normal."""
    if is_expiry:
        return "expiry"
    if range_pct >= volatile_range_pct:
        return "volatile"
    if volume <= low_volume_threshold:
        return "low_volume"
    return "normal"


def evaluate_criteria(
    comparison: ComparisonReport,
    *,
    operational_failures: int,
    rejected_orders: int,
    entry_attempts: int,
    buckets: list[ConditionBucket],
    config: ValidationConfig,
) -> list[CriterionResult]:
    """Encode the issue's three exit criteria as pass/fail results."""
    bt = comparison.backtest.total_pnl
    live = comparison.live.total_pnl
    tolerance = abs(bt) * config.pnl_tolerance_pct / 100 + config.abs_floor
    within = abs(live - bt) <= tolerance

    reject_rate = rejected_orders / entry_attempts if entry_attempts else 0.0
    no_failures = operational_failures == 0 and reject_rate <= config.max_rejected_rate

    bad_buckets = [b for b in buckets if b.failures > 0]
    edges_ok = not bad_buckets

    return [
        CriterionResult(
            "performance_within_bounds",
            within,
            f"live={live:.0f} backtest={bt:.0f} tolerance=±{tolerance:.0f}",
        ),
        CriterionResult(
            "no_operational_failures",
            no_failures,
            f"exceptions={operational_failures} reject_rate={reject_rate:.1%}",
        ),
        CriterionResult(
            "edge_cases_handled",
            edges_ok,
            f"buckets={len(buckets)} with_failures={len(bad_buckets)}",
        ),
    ]


# ── Validator ───────────────────────────────────────────────────────────


class PaperTradingValidator:
    """Replays candles through the ExecutionLoop and validates against backtest."""

    def __init__(
        self,
        *,
        strategy_factory: Callable[[], BaseStrategy],
        sizer: PositionSizer | None = None,
        slippage_model: SlippageModel | None = None,
        config: ValidationConfig | None = None,
        risk_limits: RiskLimits | None = None,
        capital: float = 1_000_000.0,
        score_filter: ScoreFilter | None = None,
    ) -> None:
        self._strategy_factory = strategy_factory
        self._sizer = sizer or FixedQuantitySizer(quantity=1)
        self._slippage = slippage_model or NoSlippage()
        self._config = config or ValidationConfig()
        self._risk_limits = risk_limits or RiskLimits()
        self._capital = capital
        self._score_filter = score_filter

    async def validate(
        self, candles_by_symbol: dict[str, pd.DataFrame]
    ) -> ValidationReport:
        strategy = self._strategy_factory()
        broker = PaperBroker(
            slippage_model=self._slippage, starting_capital=self._capital
        )
        risk = RiskManager(self._risk_limits, capital=self._capital)
        loop = ExecutionLoop(
            strategy=strategy,
            broker=broker,
            risk=risk,
            sizer=self._sizer,
            aggregator=TickAggregator(
                interval_minutes=_interval_minutes(strategy)
            ),
            decision_log=DecisionLog(),
            capital=self._capital,
            score_filter=self._score_filter,
        )

        operational_failures, failure_dates = await self._replay(loop, candles_by_symbol)

        combined = self._run_backtests(candles_by_symbol)
        comparison = LiveBacktestComparison.compare(loop.decision_log, combined)

        labels = self.classify_days(candles_by_symbol)
        buckets = self._build_buckets(loop.decision_log, labels, failure_dates)

        records = loop.decision_log.records
        rejected = sum(1 for r in records if r.action == DecisionAction.REJECTED)
        entered = sum(1 for r in records if r.action == DecisionAction.ENTERED)
        entry_attempts = entered + rejected

        criteria = evaluate_criteria(
            comparison,
            operational_failures=operational_failures,
            rejected_orders=rejected,
            entry_attempts=entry_attempts,
            buckets=buckets,
            config=self._config,
        )

        report = ValidationReport(
            comparison=comparison,
            buckets=buckets,
            operational_failures=operational_failures,
            rejected_orders=rejected,
            entry_attempts=entry_attempts,
            total_decisions=len(records),
            criteria=criteria,
        )
        logger.info(
            "paper_validation_complete",
            passed=report.passed,
            live_pnl=comparison.live.total_pnl,
            backtest_pnl=comparison.backtest.total_pnl,
            operational_failures=operational_failures,
        )
        return report

    # ── Replay ──────────────────────────────────────────────────────────

    async def _replay(
        self, loop: ExecutionLoop, candles_by_symbol: dict[str, pd.DataFrame]
    ) -> tuple[int, list[date]]:
        """Feed every candle as O/H/L/C ticks, time-ordered across symbols,
        squaring off and resetting the risk ledger at each day boundary."""
        stream = _merge_streams(candles_by_symbol)
        running_cum: dict[str, int] = {}
        failures = 0
        failure_dates: list[date] = []
        prev_date: date | None = None
        prev_ts: datetime | None = None

        for ts, symbol, row in stream:
            day = ts.date()
            if prev_ts is not None and day != prev_date:
                await loop.square_off_all(now=prev_ts)
                loop.start_new_day()
            try:
                await self._replay_candle(loop, symbol, row, ts, running_cum)
            except Exception:
                logger.exception("replay_failure", symbol=symbol, ts=str(ts))
                failures += 1
                failure_dates.append(day)
            prev_date = day
            prev_ts = ts

        if prev_ts is not None:
            await loop.square_off_all(now=prev_ts)
        return failures, failure_dates

    async def _replay_candle(
        self,
        loop: ExecutionLoop,
        symbol: str,
        row: pd.Series,
        ts: datetime,
        running_cum: dict[str, int],
    ) -> None:
        cum0 = running_cum.get(symbol, 0)
        await loop.handle_tick(symbol, float(row["open"]), ts, cum0)
        await loop.handle_tick(symbol, float(row["high"]), ts, cum0)
        await loop.handle_tick(symbol, float(row["low"]), ts, cum0)
        cum1 = cum0 + int(row["volume"])
        running_cum[symbol] = cum1
        await loop.handle_tick(symbol, float(row["close"]), ts, cum1)

    def _run_backtests(
        self, candles_by_symbol: dict[str, pd.DataFrame]
    ) -> BacktestMetrics:
        combined = BacktestMetrics(strategy_id="paper_validation")
        for symbol, candles in candles_by_symbol.items():
            engine = BacktestEngine(
                self._strategy_factory(),
                sizer=self._sizer,
                slippage_model=self._slippage,
                initial_capital=self._capital,
            )
            metrics = engine.run(candles, symbol=symbol)
            combined.total_trades += metrics.total_trades
            combined.winning_trades += metrics.winning_trades
            combined.losing_trades += metrics.losing_trades
            combined.total_net_pnl += metrics.total_net_pnl
        return combined

    # ── Condition bucketing ─────────────────────────────────────────────

    def classify_days(
        self, candles_by_symbol: dict[str, pd.DataFrame]
    ) -> dict[date, str]:
        """Label each calendar day from the candle distribution."""
        daily = _daily_metrics(candles_by_symbol)
        if not daily:
            return {}
        ranges = pd.Series([m[0] for m in daily.values()])
        volumes = pd.Series([m[1] for m in daily.values()])
        volatile_threshold = float(ranges.quantile(VOLATILE_QUANTILE))
        low_volume_threshold = float(volumes.quantile(LOW_VOLUME_QUANTILE))
        return {
            day: classify_day(
                is_expiry=is_expiry_week(day),
                range_pct=range_pct,
                volume=volume,
                volatile_range_pct=volatile_threshold,
                low_volume_threshold=low_volume_threshold,
            )
            for day, (range_pct, volume) in daily.items()
        }

    def _build_buckets(
        self,
        log: DecisionLog,
        labels: dict[date, str],
        failure_dates: list[date],
    ) -> list[ConditionBucket]:
        agg: dict[str, ConditionBucket] = {
            cond: ConditionBucket(cond, 0, 0, 0.0, 0)
            for cond in set(labels.values())
        }
        for cond in labels.values():
            agg[cond].days += 1
        for failed_day in failure_dates:
            failed_label = labels.get(failed_day)
            if failed_label is not None:
                agg[failed_label].failures += 1
        for record in log.records:
            if record.action != DecisionAction.EXIT:
                continue
            label = labels.get(record.timestamp.date())
            if label is None:
                continue
            agg[label].trades += 1
            agg[label].pnl += record.pnl or 0.0
        return list(agg.values())


# ── Module-level helpers ────────────────────────────────────────────────


def _interval_minutes(strategy: BaseStrategy) -> int:
    digits = "".join(c for c in strategy.config.interval.name if c.isdigit())
    return int(digits) if digits else 5


def _merge_streams(
    candles_by_symbol: dict[str, pd.DataFrame],
) -> list[tuple[datetime, str, pd.Series]]:
    rows: list[tuple[datetime, str, pd.Series]] = []
    for symbol, candles in candles_by_symbol.items():
        for _, row in candles.iterrows():
            rows.append((row["timestamp"], symbol, row))
    rows.sort(key=lambda item: item[0])
    return rows


def _daily_metrics(
    candles_by_symbol: dict[str, pd.DataFrame],
) -> dict[date, tuple[float, float]]:
    """Per-day (mean intraday range %, total volume) across all symbols."""
    range_sums: dict[date, float] = {}
    range_counts: dict[date, int] = {}
    volume_sums: dict[date, float] = {}
    for candles in candles_by_symbol.values():
        for _, row in candles.iterrows():
            day = row["timestamp"].date()
            open_ = float(row["open"]) or 1.0
            range_pct = (float(row["high"]) - float(row["low"])) / open_ * 100
            range_sums[day] = range_sums.get(day, 0.0) + range_pct
            range_counts[day] = range_counts.get(day, 0) + 1
            volume_sums[day] = volume_sums.get(day, 0.0) + float(row["volume"])
    return {
        day: (range_sums[day] / range_counts[day], volume_sums[day])
        for day in range_sums
    }
