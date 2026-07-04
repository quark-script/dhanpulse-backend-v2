# Volatility-Gated Mean-Reversion Filter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `ScoreFilter` that admits only the proven `mean_reversion` /
volatile / high-ATR pocket, wire it into the #36 replay harness, and validate on
real data that gated PnL is net-positive and beats ungated.

**Architecture:** One filter class in the existing `ScoreFilter` seam, a one-line
`score_filter` pass-through in `PaperTradingValidator`, and a replay-validation
script. No new subsystems; the backtest path stays ungated so a single run
contrasts gated-live vs ungated-backtest PnL.

**Tech Stack:** Python 3.12, pandas, existing `app/engine/live` loop + validator,
`app/indicators/atr.py`, `app/backtesting/regime.py`, pytest.

## Global Constraints

- `ScoreFilter` protocol: `evaluate(signal, candles) -> ScoreResult` where
  `ScoreResult(accepted: bool, score: float | None, reason: str)`.
- `atr_pct` must match `app/features/volatility.py`:
  `ATRIndicator(period=14).compute(candles).iloc[-1] / candles["close"].iloc[-1] * 100`.
- `StrategyId.MEAN_REVERSION == "mean_reversion"` (StrEnum — string compare works).
- `MarketRegime.VOLATILE == "volatile"` (StrEnum).
- Deployable threshold: `min_atr_pct = 0.30`.
- Commits reference the issue: `refs #48`. End messages with
  `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`.
- ruff + mypy clean (pandas-stubs note excepted, as elsewhere).

---

### Task 1: VolatilityRegimeFilter

**Files:**
- Modify: `app/engine/live/score_filter.py` (add class beside `PassThroughScoreFilter`)
- Test: `tests/unit/test_volatility_regime_filter.py`

**Interfaces:**
- Consumes: `ScoreFilter` protocol + `ScoreResult` (same file); `ATRIndicator`
  from `app.indicators.atr`; `MarketRegime` from `app.backtesting.regime`;
  `Signal` from `app.domain.prediction`.
- Produces: `VolatilityRegimeFilter(regime_calendar, min_atr_pct=0.30,
  strategy_id="mean_reversion", require_regime=MarketRegime.VOLATILE)` with
  `evaluate(signal, candles) -> ScoreResult`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_volatility_regime_filter.py
"""Tests for the volatility-gated mean-reversion score filter."""

from datetime import date, datetime

import numpy as np
import pandas as pd

from app.backtesting.regime import MarketRegime
from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.engine.live.score_filter import VolatilityRegimeFilter


def _candles(atr_pct_target: float, n: int = 30) -> pd.DataFrame:
    # Build bars whose ATR(14) as %-of-close ~= atr_pct_target.
    close = 100.0
    rng = atr_pct_target / 100.0 * close  # per-bar high-low range
    ts = pd.date_range("2025-01-02 09:30", periods=n, freq="5min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": close,
            "high": close + rng / 2,
            "low": close - rng / 2,
            "close": close,
            "volume": 1000,
        }
    )


def _signal(strategy=StrategyId.MEAN_REVERSION, ts=datetime(2025, 1, 2, 9, 30)):
    return Signal(
        symbol="TEST",
        direction=DirectionType.LONG,
        strategy_id=strategy,
        entry_price=100.0,
        stop_loss=99.0,
        target=102.0,
        timestamp=ts,
    )


_CAL = pd.Series({date(2025, 1, 2): MarketRegime.VOLATILE,
                  date(2025, 1, 3): MarketRegime.RANGE})


class TestVolatilityRegimeFilter:
    def test_accepts_pocket_signal(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(), _candles(0.5))
        assert res.accepted
        assert res.score is not None and res.score >= 0.30

    def test_rejects_non_volatile_regime(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(ts=datetime(2025, 1, 3, 9, 30)), _candles(0.5))
        assert not res.accepted
        assert res.reason == "regime not volatile"

    def test_rejects_date_absent_from_calendar(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(ts=datetime(2025, 6, 1, 9, 30)), _candles(0.5))
        assert not res.accepted
        assert res.reason == "regime not volatile"

    def test_rejects_low_atr(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(), _candles(0.1))
        assert not res.accepted
        assert res.reason == "atr_pct below floor"

    def test_rejects_non_mean_reversion_strategy(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(strategy=StrategyId.ORB), _candles(0.5))
        assert not res.accepted
        assert res.reason == "not target strategy"

    def test_falls_back_to_last_candle_when_timestamp_none(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        sig = _signal()
        sig.timestamp = None
        res = f.evaluate(sig, _candles(0.5))  # last candle date is 2025-01-02
        assert res.accepted

    def test_rejects_when_too_few_candles_for_atr(self):
        f = VolatilityRegimeFilter(_CAL, min_atr_pct=0.30)
        res = f.evaluate(_signal(), _candles(0.5, n=3))
        assert not res.accepted
        assert res.reason == "insufficient candles for atr"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/unit/test_volatility_regime_filter.py -q`
Expected: FAIL — `ImportError: cannot import name 'VolatilityRegimeFilter'`.

- [ ] **Step 3: Implement the filter**

Add to `app/engine/live/score_filter.py` (extend imports as needed):

```python
# add to the top-level imports (not under TYPE_CHECKING — used at runtime)
import pandas as pd

from app.backtesting.regime import MarketRegime
from app.indicators.atr import ATRIndicator
```

```python
class VolatilityRegimeFilter:
    """Admit only the proven pocket: mean_reversion signals on a volatile day
    with high realised volatility (atr_pct >= floor).

    See docs/superpowers/specs/2026-07-04-volatility-gated-mean-reversion-design.md.
    """

    def __init__(
        self,
        regime_calendar: pd.Series,
        *,
        min_atr_pct: float = 0.30,
        strategy_id: str = "mean_reversion",
        require_regime: MarketRegime = MarketRegime.VOLATILE,
    ) -> None:
        self._calendar = regime_calendar
        self._min_atr_pct = min_atr_pct
        self._strategy_id = strategy_id
        self._require_regime = require_regime
        self._atr = ATRIndicator(period=14)

    def evaluate(self, signal: Signal, candles: pd.DataFrame) -> ScoreResult:
        if signal.strategy_id != self._strategy_id:
            return ScoreResult(accepted=False, reason="not target strategy")

        ts = signal.timestamp
        if ts is None:
            ts = pd.Timestamp(candles["timestamp"].iloc[-1])
        day = pd.Timestamp(ts).date()

        if self._calendar.get(day) != self._require_regime:
            return ScoreResult(accepted=False, reason="regime not volatile")

        atr = self._atr.compute(candles)
        last_atr = atr.iloc[-1]
        if pd.isna(last_atr):
            return ScoreResult(
                accepted=False, reason="insufficient candles for atr"
            )
        atr_pct = float(last_atr / candles["close"].iloc[-1] * 100)
        if atr_pct < self._min_atr_pct:
            return ScoreResult(accepted=False, reason="atr_pct below floor")

        return ScoreResult(accepted=True, score=atr_pct, reason="pocket")
```

Note: `Signal` is currently only imported under `TYPE_CHECKING` in this file;
move it (and add `pandas as pd`) to runtime imports since `evaluate` uses them.

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/unit/test_volatility_regime_filter.py -q`
Expected: PASS (7 tests). Then `poetry run ruff check app/engine/live/score_filter.py tests/unit/test_volatility_regime_filter.py` and `poetry run mypy app/engine/live/score_filter.py` (only the pandas-stubs note allowed).

- [ ] **Step 5: Commit**

```bash
git add app/engine/live/score_filter.py tests/unit/test_volatility_regime_filter.py
git commit -m "Add VolatilityRegimeFilter for the mean-reversion pocket (refs #48)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: Wire score_filter into PaperTradingValidator

**Files:**
- Modify: `app/engine/live/validation.py` (`PaperTradingValidator.__init__` + `validate`)
- Test: `tests/unit/test_validation_score_filter.py`

**Interfaces:**
- Consumes: `ScoreFilter` protocol; `ExecutionLoop(score_filter=...)` (already
  supported).
- Produces: `PaperTradingValidator(..., score_filter: ScoreFilter | None = None)`
  that passes the filter into the `ExecutionLoop`.

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_validation_score_filter.py
"""PaperTradingValidator forwards a score_filter into its ExecutionLoop."""

from app.engine.live.score_filter import PassThroughScoreFilter
from app.engine.live.validation import PaperTradingValidator
from app.backtesting.comparison import build_default_catalog


def test_validator_stores_score_filter():
    f = PassThroughScoreFilter()
    v = PaperTradingValidator(
        strategy_factory=lambda: build_default_catalog().get("mean_reversion"),
        score_filter=f,
    )
    assert v._score_filter is f


def test_validator_defaults_score_filter_to_none():
    v = PaperTradingValidator(
        strategy_factory=lambda: build_default_catalog().get("mean_reversion"),
    )
    assert v._score_filter is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `poetry run pytest tests/unit/test_validation_score_filter.py -q`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'score_filter'`.

- [ ] **Step 3: Implement the wiring**

In `app/engine/live/validation.py`, add the param to `__init__` (keep it keyword,
alongside the other keyword params) and store it:

```python
        config: ValidationConfig | None = None,
        risk_limits: RiskLimits | None = None,
        capital: float = 1_000_000.0,
        score_filter: ScoreFilter | None = None,
    ) -> None:
        ...
        self._capital = capital
        self._score_filter = score_filter
```

Add the import at the top of the file:
```python
from app.engine.live.score_filter import ScoreFilter
```
(if only needed for typing, import under `TYPE_CHECKING`).

In `validate`, pass it into the `ExecutionLoop(...)` construction:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `poetry run pytest tests/unit/test_validation_score_filter.py -q`
Expected: PASS (2 tests). Confirm no regression:
`poetry run pytest tests/unit -k "validation or execution_loop" -q`. Then ruff +
mypy on `app/engine/live/validation.py`.

- [ ] **Step 5: Commit**

```bash
git add app/engine/live/validation.py tests/unit/test_validation_score_filter.py
git commit -m "Wire optional score_filter into PaperTradingValidator (refs #48)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Replay-validation script + real-DB smoke run

**Files:**
- Create: `scripts/validate_gated_mean_reversion.py`

**Interfaces:**
- Consumes: `VolatilityRegimeFilter` (Task 1); `PaperTradingValidator(...,
  score_filter=)` (Task 2); candle + regime-calendar loaders (copy the async
  loaders from `scripts/edge_discovery.py`: `load_candles`,
  `load_regime_calendar`, `NIFTY_SYMBOL`, `VIX_SYMBOL`).
- Produces: a CLI that prints live-gated vs backtest-ungated PnL.

- [ ] **Step 1: Write the script**

```python
# scripts/validate_gated_mean_reversion.py
"""CLI: validate the volatility-gated mean-reversion pocket via #36 replay (refs #48).

Runs the mean_reversion strategy through PaperTradingValidator with the
VolatilityRegimeFilter, so the live (gated) path is contrasted against the
backtest (ungated) path over the same backfilled candles. Prints the PnL
comparison — success = gated live PnL is net-positive and beats ungated.

Example:
  uv run python scripts/validate_gated_mean_reversion.py \
    --symbols RELIANCE,INDUSINDBK,ADANIENT,HEROMOTOCO,TRENT \
    --start 2024-04-22 --end 2026-04-20
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta

import structlog

logging.basicConfig(level=logging.INFO, format="%(message)s")
for noisy in ("sqlalchemy.engine", "app.strategies", "app.backtesting",
              "app.engine", "app.indicators", "app.features", "app.services.risk"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

from app.backtesting.comparison import build_default_catalog  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.session import close_engine  # noqa: E402
from app.engine.live.score_filter import VolatilityRegimeFilter  # noqa: E402
from app.engine.live.validation import PaperTradingValidator  # noqa: E402
from scripts.edge_discovery import load_candles, load_regime_calendar  # noqa: E402

logger = structlog.get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    end = datetime.now(IST).date()
    start = end - timedelta(days=365 * 2)
    p.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=["RELIANCE", "INDUSINDBK", "ADANIENT", "HEROMOTOCO", "TRENT"],
    )
    p.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(start, datetime.min.time(), tzinfo=IST),
    )
    p.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(end, datetime.min.time(), tzinfo=IST),
    )
    p.add_argument("--interval", type=int, default=5)
    p.add_argument("--min-atr-pct", type=float, default=0.30)
    return p.parse_args()


async def main() -> None:
    setup_logging()
    set_correlation_id()
    args = parse_args()

    candles = await load_candles(args.symbols, args.start, args.end, args.interval)
    if not candles:
        print("No candles loaded — nothing to validate.")
        await close_engine()
        return
    regime_calendar = await load_regime_calendar(args.start, args.end, args.interval)
    await close_engine()

    if regime_calendar is None:
        print("No regime calendar (need NIFTY + INDIA VIX candles).")
        return

    gate = VolatilityRegimeFilter(regime_calendar, min_atr_pct=args.min_atr_pct)
    validator = PaperTradingValidator(
        strategy_factory=lambda: build_default_catalog().get("mean_reversion"),
        score_filter=gate,
    )
    report = await validator.validate(candles)
    c = report.comparison

    print()
    print("=" * 78)
    print("GATED MEAN-REVERSION VALIDATION (#48) — replay")
    print("=" * 78)
    print(f"  window: {args.start.date()} -> {args.end.date()}  "
          f"symbols={len(candles)}  min_atr_pct={args.min_atr_pct}")
    print("-" * 78)
    print(f"  GATED   (live):     {c.live.trades:>4} trades  "
          f"pnl={c.live.total_pnl:>14,.0f}  win={c.live.win_rate:.1%}")
    print(f"  UNGATED (backtest): {c.backtest.trades:>4} trades  "
          f"pnl={c.backtest.total_pnl:>14,.0f}  win={c.backtest.win_rate:.1%}")
    print("-" * 78)
    verdict = ("PASS — gated net-positive and beats ungated"
               if c.live.total_pnl > 0 and c.live.total_pnl > c.backtest.total_pnl
               else "REVIEW — gate did not clear the bar")
    print(f"  RESULT: {verdict}")
    print("=" * 78)


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 2: Lint**

Run: `poetry run ruff check scripts/validate_gated_mean_reversion.py`
Expected: pass (fix import ordering / conversion-flag nits if flagged).

- [ ] **Step 3: Real-DB smoke run (acceptance)**

Ensure the DB container is up (`docker start dhan-pulse-db-1`), then run over a
handful of the pocket's strongest symbols:

Run:
```bash
poetry run python scripts/validate_gated_mean_reversion.py \
  --symbols RELIANCE,INDUSINDBK,ADANIENT,HEROMOTOCO,TRENT,ONGC,DRREDDY \
  --start 2024-04-22 --end 2026-04-20
```
Expected: the script prints the comparison and a `PASS`/`REVIEW` line. Capture the
numbers. If `REVIEW` (gated not net-positive or not beating ungated in replay),
STOP and investigate the replay-vs-backtest divergence before any further work —
do not massage thresholds to force a pass.

- [ ] **Step 4: Record the result + commit**

Append the smoke-run numbers to `app/research/FINDINGS.md` under a new
"Replay validation" heading (gated vs ungated PnL, trade counts, win rates,
verdict). Then:

```bash
git add scripts/validate_gated_mean_reversion.py app/research/FINDINGS.md
git commit -m "Add gated mean-reversion replay validation + record result (closes #48)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Self-Review

- **Spec coverage:** VolatilityRegimeFilter (Task 1) ✓; validator wiring (Task 2)
  ✓; validation script + real-DB smoke run (Task 3) ✓; TDD filter tests (Task 1)
  ✓; non-goals respected (no live regime provider, no broker/#37/#38). All spec
  sections map to a task.
- **Placeholders:** none — every step has concrete code/commands.
- **Type consistency:** `evaluate(signal, candles) -> ScoreResult`; `ScoreResult`
  fields `accepted/score/reason`; `min_atr_pct=0.30`; `strategy_id="mean_reversion"`
  compared against `StrategyId` StrEnum; `regime_calendar` a `pd.Series` with
  `.get(date)` — consistent across tasks and matching the codebase.
