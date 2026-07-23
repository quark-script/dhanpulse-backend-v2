# Swing Edge Discovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure net-of-cost expectancy of a 3-family long-only swing catalog (momentum rank, pullback, 52-week breakout) on NIFTY 200 daily bars through the existing Edge Discovery Lab, before writing any live code.

**Architecture:** New delivery (CNC) cost model beside the intraday one; NIFTY 200 daily-candle backfill reusing `fetch_daily_range`; pure-pandas swing signal rules + a small daily simulator producing the same signal-outcome table shape the lab already consumes; `expectancy.py`/`edge_report.py` reused unchanged.

**Tech Stack:** Python 3.12, pandas/numpy, SQLAlchemy async + asyncpg, httpx, pytest. Spec: `docs/superpowers/specs/2026-07-23-swing-edge-discovery-design.md`.

## Global Constraints

- Branch: `phase-9/swing-edge-lab`. Commits reference issues (#53, #50, #51, #52) and end with `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.
- TDD: every code task writes the failing test FIRST and shows it fail before implementing.
- Test runner: `.venv/bin/pytest`. Lint: `.venv/bin/ruff check <files>`. Types: `.venv/bin/mypy <files>` (verify any errors are pre-existing via `git stash` before blaming your change).
- No look-ahead anywhere: signals computed on day *t* close may only cause fills at day *t+1* open (hard stops may fill intraday on *t+1*).
- Every swing label uses the DELIVERY cost model, never the intraday one.
- Decision bar (pre-registered): ROBUST requires `ci_low > +0.15%` per trade (survivorship-bias margin) — encoded as `EdgeReportConfig(cost_floor_pct=0.15)`.
- DB: local Postgres in Docker (`dhan-pulse-db-1`, port 5434). Dhan API needs a fresh token in `.env` (`DHAN_ACCESS_TOKEN` — ~24h JWT; if 401s appear, ask the user to regenerate at web.dhan.co).
- Timestamps in the DB are tz-aware UTC; daily (1440) candles anchor at IST midnight = previous UTC day. ANY date-bucketing must convert to `Asia/Kolkata` first.

---

### Task 1: Delivery (CNC) cost model (#53)

**Files:**
- Modify: `app/domain/cost.py`
- Modify: `app/labels/cost_model.py`
- Test: `tests/unit/test_delivery_cost.py` (new)

**Interfaces:**
- Consumes: existing `CostBreakdown` model.
- Produces: `DeliveryCostConfig` (pydantic model), `calculate_delivery_cost(price: float, quantity: int, config: DeliveryCostConfig | None = None) -> CostBreakdown`, `delivery_net_return_pct(gross_return_pct: float, price: float, quantity: int, config: DeliveryCostConfig | None = None) -> float`, all importable from `app.labels.cost_model`. `CostBreakdown` gains field `dp_charge: float = 0.0` (default keeps intraday callers unchanged).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_delivery_cost.py`:

```python
"""Tests for the delivery (CNC) cost model.

Hand-computed fixture: price 500, qty 100 -> single-leg turnover 50,000.
  Brokerage: 0 (Dhan delivery is free)
  STT: 0.1% x 2 sides            = 100.00
  NSE txn: 0.00297% x 2 sides    =   2.97
  SEBI: 0.0001% x 2 sides        =   0.10
  Stamp: 0.015% buy only         =   7.50
  DP charge (per sell)           =  15.34
  GST: 18% x (nse + dp)          =   3.2958
  total                          = 129.2058  -> 0.2584% of 50,000
"""

import pytest

from app.labels.cost_model import (
    calculate_delivery_cost,
    delivery_net_return_pct,
)


class TestCalculateDeliveryCost:
    def test_zero_brokerage(self):
        assert calculate_delivery_cost(500.0, 100).brokerage == 0.0

    def test_stt_both_sides(self):
        assert calculate_delivery_cost(500.0, 100).stt == pytest.approx(100.0)

    def test_nse_charges(self):
        assert calculate_delivery_cost(500.0, 100).nse_charges == pytest.approx(2.97)

    def test_sebi_fee(self):
        assert calculate_delivery_cost(500.0, 100).sebi_fee == pytest.approx(0.10)

    def test_stamp_duty_buy_only(self):
        assert calculate_delivery_cost(500.0, 100).stamp_duty == pytest.approx(7.50)

    def test_dp_charge_flat(self):
        assert calculate_delivery_cost(500.0, 100).dp_charge == pytest.approx(15.34)

    def test_gst_on_charges_and_dp(self):
        assert calculate_delivery_cost(500.0, 100).gst == pytest.approx(3.30, abs=0.01)

    def test_total_and_pct(self):
        b = calculate_delivery_cost(500.0, 100)
        assert b.total == pytest.approx(129.21, abs=0.01)
        assert b.total_pct == pytest.approx(0.2584, abs=0.0002)

    def test_dp_charge_dominates_small_trades(self):
        # Rs 5,000 position: flat DP makes pct cost much worse.
        small = calculate_delivery_cost(50.0, 100)
        big = calculate_delivery_cost(500.0, 100)
        assert small.total_pct > big.total_pct

    def test_zero_turnover_no_division_error(self):
        assert calculate_delivery_cost(0.0, 0).total_pct == 0.0


class TestDeliveryNetReturn:
    def test_subtracts_round_trip_cost(self):
        net = delivery_net_return_pct(1.0, 500.0, 100)
        assert net == pytest.approx(1.0 - 0.2584, abs=0.001)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_delivery_cost.py -v`
Expected: FAIL — `ImportError: cannot import name 'calculate_delivery_cost'`

- [ ] **Step 3: Implement**

In `app/domain/cost.py`, add `dp_charge: float = 0.0` to `CostBreakdown` (after `gst`), and append:

```python
class DeliveryCostConfig(BaseModel):
    """Dhan CNC equity delivery on NSE."""

    stt_pct_per_side: float = 0.1
    nse_transaction_pct: float = 0.00297
    sebi_fee_pct: float = 0.0001
    stamp_duty_buy_pct: float = 0.015
    dp_charge: float = 15.34  # per ISIN per sell day, ex-GST
    gst_pct: float = 18.0
```

In `app/labels/cost_model.py`, extend the module docstring with the delivery
schedule, import `DeliveryCostConfig`, and append:

```python
DELIVERY_CONFIG = DeliveryCostConfig()


def calculate_delivery_cost(
    price: float,
    quantity: int,
    config: DeliveryCostConfig | None = None,
) -> CostBreakdown:
    """Round-trip (buy + sell) cost for a CNC delivery equity trade.

    Dhan charges zero brokerage on delivery, but STT applies to BOTH sides
    (vs sell-only intraday) and each sell incurs a flat DP charge.
    """
    cfg = config or DELIVERY_CONFIG
    turnover = price * quantity  # single leg

    stt = turnover * 2 * cfg.stt_pct_per_side / 100
    nse_charges = turnover * 2 * cfg.nse_transaction_pct / 100
    sebi_fee = turnover * 2 * cfg.sebi_fee_pct / 100
    stamp_duty = turnover * cfg.stamp_duty_buy_pct / 100
    dp_charge = cfg.dp_charge if turnover > 0 else 0.0
    gst = (nse_charges + dp_charge) * cfg.gst_pct / 100

    total = stt + nse_charges + sebi_fee + stamp_duty + dp_charge + gst
    total_pct = (total / turnover) * 100 if turnover > 0 else 0.0

    return CostBreakdown(
        brokerage=0.0,
        stt=round(stt, 2),
        nse_charges=round(nse_charges, 2),
        sebi_fee=round(sebi_fee, 2),
        stamp_duty=round(stamp_duty, 2),
        gst=round(gst, 2),
        dp_charge=round(dp_charge, 2),
        total=round(total, 2),
        total_pct=round(total_pct, 4),
    )


def delivery_net_return_pct(
    gross_return_pct: float,
    price: float,
    quantity: int,
    config: DeliveryCostConfig | None = None,
) -> float:
    """Net return after round-trip delivery costs."""
    cost = calculate_delivery_cost(price, quantity, config)
    return round(gross_return_pct - cost.total_pct, 4)
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/pytest tests/unit/test_delivery_cost.py tests/unit/ -q`
Expected: all PASS (existing intraday cost tests must be untouched by the `dp_charge` default).

- [ ] **Step 5: Lint, type-check, commit**

```bash
.venv/bin/ruff check app/domain/cost.py app/labels/cost_model.py tests/unit/test_delivery_cost.py
.venv/bin/mypy app/labels/cost_model.py
git add app/domain/cost.py app/labels/cost_model.py tests/unit/test_delivery_cost.py
git commit -m "Add delivery (CNC) cost model for swing trades (closes #53)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: NIFTY 200 instrument mapping + seed script (#50, part 1)

**Files:**
- Create: `app/data_providers/dhan/instrument_master.py`
- Create: `scripts/seed_nifty200_stocks.py`
- Test: `tests/unit/test_instrument_master.py` (new)

**Interfaces:**
- Consumes: `StockModel` (`app/db/models/stock.py`), existing seed pattern (`app/db/seeds/nifty50.py`), known-good IDs in `app/data_providers/dhan/security_map.py`.
- Produces: `map_symbols_to_security_ids(master: pd.DataFrame, symbols: list[str]) -> tuple[dict[str, str], list[str]]` (mapped, missing) in `app.data_providers.dhan.instrument_master`; runnable seed script.

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_instrument_master.py`:

```python
"""Tests for Dhan instrument-master symbol mapping."""

import pandas as pd

from app.data_providers.dhan.instrument_master import map_symbols_to_security_ids


def _master() -> pd.DataFrame:
    # Minimal slice of Dhan's api-scrip-master.csv shape.
    return pd.DataFrame(
        {
            "SEM_EXM_EXCH_ID": ["NSE", "NSE", "BSE", "NSE"],
            "SEM_SERIES": ["EQ", "EQ", "EQ", "BE"],
            "SEM_INSTRUMENT_NAME": ["EQUITY", "EQUITY", "EQUITY", "EQUITY"],
            "SEM_TRADING_SYMBOL": ["RELIANCE", "TCS", "RELIANCE", "SUZLON"],
            "SEM_SMST_SECURITY_ID": [2885, 11536, 500325, 12018],
        }
    )


class TestMapSymbols:
    def test_maps_nse_eq_rows(self):
        mapped, missing = map_symbols_to_security_ids(_master(), ["RELIANCE", "TCS"])
        assert mapped == {"RELIANCE": "2885", "TCS": "11536"}
        assert missing == []

    def test_ignores_bse_and_non_eq_series(self):
        mapped, missing = map_symbols_to_security_ids(_master(), ["SUZLON"])
        assert mapped == {}
        assert missing == ["SUZLON"]

    def test_missing_symbol_reported(self):
        mapped, missing = map_symbols_to_security_ids(_master(), ["NOSUCH"])
        assert missing == ["NOSUCH"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_instrument_master.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `app/data_providers/dhan/instrument_master.py`**

```python
"""Map NSE equity symbols to Dhan security IDs via the instrument master CSV.

Dhan publishes its full scrip master at DHAN_MASTER_URL; NSE publishes index
constituent lists (e.g. NIFTY 200) at NSE archives. Pure mapping logic lives
here; download + DB seeding is in scripts/seed_nifty200_stocks.py.
"""

from __future__ import annotations

import pandas as pd

DHAN_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
NIFTY200_LIST_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"
)


def map_symbols_to_security_ids(
    master: pd.DataFrame, symbols: list[str]
) -> tuple[dict[str, str], list[str]]:
    """Resolve symbols against NSE EQ equity rows of the Dhan master.

    Returns (symbol -> security_id as str, missing symbols in input order).
    """
    eq = master[
        (master["SEM_EXM_EXCH_ID"] == "NSE")
        & (master["SEM_SERIES"] == "EQ")
        & (master["SEM_INSTRUMENT_NAME"] == "EQUITY")
    ]
    by_symbol = dict(
        zip(
            eq["SEM_TRADING_SYMBOL"].astype(str),
            eq["SEM_SMST_SECURITY_ID"].astype(int).astype(str),
            strict=True,
        )
    )
    mapped: dict[str, str] = {}
    missing: list[str] = []
    for sym in symbols:
        if sym in by_symbol:
            mapped[sym] = by_symbol[sym]
        else:
            missing.append(sym)
    return mapped, missing
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/pytest tests/unit/test_instrument_master.py -v`
Expected: 3 PASS.

- [ ] **Step 5: Write `scripts/seed_nifty200_stocks.py`**

No unit test (thin I/O script following `seed_nifty50_stocks.py` pattern); its safety net is the built-in cross-check against `security_map.py` plus idempotent upserts.

```python
"""CLI: seed the stocks table with NIFTY 200 constituents mapped to Dhan IDs.

Downloads NSE's ind_nifty200list.csv and Dhan's api-scrip-master.csv, joins
them, cross-checks a few known IDs against security_map.py (fails loudly if
Dhan changed its CSV columns), then upserts into `stocks`. Idempotent.

Run: .venv/bin/python scripts/seed_nifty200_stocks.py
"""

from __future__ import annotations

import asyncio
import io

import httpx
import pandas as pd
from sqlalchemy.dialects.postgresql import insert

from app.core.config import settings
from app.core.logging import set_correlation_id, setup_logging
from app.data_providers.dhan.instrument_master import (
    DHAN_MASTER_URL,
    NIFTY200_LIST_URL,
    map_symbols_to_security_ids,
)
from app.data_providers.dhan.security_map import NIFTY_50_STOCKS
from app.db.models.stock import StockModel
from app.db.session import _get_session_factory, close_engine

# NSE archives block default clients; a browser UA is required.
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}


async def _download(url: str) -> pd.DataFrame:
    async with httpx.AsyncClient(headers=_HEADERS, timeout=60) as client:
        resp = await client.get(url, follow_redirects=True)
        resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))


def _cross_check(mapped: dict[str, str]) -> None:
    """Known NIFTY-50 IDs must match security_map.py, else the join is wrong."""
    checked = 0
    for sym, info in NIFTY_50_STOCKS.items():
        if sym in mapped:
            if mapped[sym] != str(info.security_id):
                raise SystemExit(
                    f"Cross-check FAILED for {sym}: master says "
                    f"{mapped[sym]}, security_map says {info.security_id}"
                )
            checked += 1
    if checked < 20:
        raise SystemExit(f"Cross-check too thin ({checked} symbols) — join broken?")
    print(f"Cross-check OK: {checked} known IDs match security_map.py")


async def main() -> None:
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")

    nifty200 = await _download(NIFTY200_LIST_URL)
    master = await _download(DHAN_MASTER_URL)

    constituents = nifty200[nifty200["Series"] == "EQ"]
    symbols = constituents["Symbol"].astype(str).tolist()
    names = dict(
        zip(constituents["Symbol"].astype(str), constituents["Company Name"], strict=True)
    )
    mapped, missing = map_symbols_to_security_ids(master, symbols)
    _cross_check(mapped)

    rows = [
        {
            "symbol": sym,
            "name": str(names.get(sym, sym))[:100],
            "is_index": False,
            "is_active": True,
            "dhan_security_id": sec_id,
        }
        for sym, sec_id in mapped.items()
    ]

    factory = _get_session_factory()
    try:
        async with factory() as session:
            stmt = insert(StockModel).values(rows)
            stmt = stmt.on_conflict_do_update(
                index_elements=["symbol"],
                set_={
                    "dhan_security_id": stmt.excluded.dhan_security_id,
                    "name": stmt.excluded.name,
                    "is_active": stmt.excluded.is_active,
                },
            )
            await session.execute(stmt)
            await session.commit()
    finally:
        await close_engine()

    print(f"Upserted {len(rows)} NIFTY 200 stocks; missing from master: {missing}")


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 6: Run the seed script against the local DB**

Run: `.venv/bin/python scripts/seed_nifty200_stocks.py`
Expected: `Cross-check OK: ...` then `Upserted ~200 NIFTY 200 stocks; missing from master: []` (a handful missing is tolerable — record them; a cross-check failure means Dhan's CSV columns changed → fix `map_symbols_to_security_ids` column names, not the check).

- [ ] **Step 7: Lint + commit**

```bash
.venv/bin/ruff check app/data_providers/dhan/instrument_master.py scripts/seed_nifty200_stocks.py tests/unit/test_instrument_master.py
git add app/data_providers/dhan/instrument_master.py scripts/seed_nifty200_stocks.py tests/unit/test_instrument_master.py
git commit -m "Map + seed NIFTY 200 universe from Dhan instrument master (refs #50)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: Daily-candle universe backfill (#50, part 2)

**Files:**
- Create: `scripts/backfill_daily_universe.py`

**Interfaces:**
- Consumes: `backfill_symbol_daily(provider, symbol, start, end)` from `scripts/backfill_daily_indices.py` (sibling import — `sys.path[0]` is `scripts/` when run as a script), `StockModel`.
- Produces: daily candles (`interval_minutes=1440`) for ~200 equities, 2014→now, in the `candles` table.

- [ ] **Step 1: Write the script**

No unit test (thin orchestration over the already-tested `fetch_daily_range` + `bulk_upsert` path; idempotent).

```python
"""CLI: backfill DAILY candles (interval_minutes=1440) for all active equities.

Generalizes backfill_daily_indices.py to the whole stocks table. Dhan's daily
endpoint reaches ~2014 for NSE equities. Idempotent (ON CONFLICT DO NOTHING).

Run: .venv/bin/python scripts/backfill_daily_universe.py --start 2014-01-01
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime

import structlog

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from backfill_daily_indices import backfill_symbol_daily  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.data_providers.dhan.client import DhanClient  # noqa: E402
from app.data_providers.dhan.provider import DhanDataProvider  # noqa: E402
from app.db.models.stock import StockModel  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from sqlalchemy import select  # noqa: E402

logger = structlog.get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime(2014, 1, 1, tzinfo=IST),
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.now(IST),
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.dhan_access_token or not settings.dhan_client_id:
        raise SystemExit("DHAN_ACCESS_TOKEN or DHAN_CLIENT_ID not set in .env")

    factory = _get_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(StockModel.symbol)
            .where(
                StockModel.is_index.is_(False),
                StockModel.is_active.is_(True),
                StockModel.dhan_security_id.is_not(None),
            )
            .order_by(StockModel.symbol)
        )
        symbols = [row[0] for row in result.all()]

    print(f"Backfilling daily candles for {len(symbols)} equities...")
    client = DhanClient(
        access_token=settings.dhan_access_token,
        client_id=settings.dhan_client_id,
    )
    provider = DhanDataProvider(client=client)
    total_stored = 0
    failures: list[str] = []
    try:
        for i, symbol in enumerate(symbols, 1):
            try:
                fetched, stored, errors = await backfill_symbol_daily(
                    provider, symbol, args.start, args.end
                )
            except Exception as exc:  # keep going; report at the end
                failures.append(f"{symbol}: {exc}")
                continue
            total_stored += stored
            print(f"  [{i}/{len(symbols)}] {symbol}: fetched={fetched} stored={stored} errors={len(errors)}")
    finally:
        await client.close()
        await close_engine()
    print(f"Done. stored={total_stored}, failures={len(failures)}")
    for f in failures:
        print(f"  FAILED {f}")


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 2: Smoke-run on one chunk, then full run in background**

First verify plumbing quickly (comment nothing out — just a narrow window):
Run: `.venv/bin/python scripts/backfill_daily_universe.py --start 2024-01-01 --end 2024-02-01`
Expected: per-symbol lines with `stored>0`, no failures.

Then run the full backfill IN BACKGROUND (takes ~15-30 min at 0.3 s/chunk pacing):
Run: `.venv/bin/python scripts/backfill_daily_universe.py --start 2014-01-01`
Expected: `Done. stored=~500,000` total; some symbols legitimately start later than 2014 (recent listings) — smaller counts are fine, hard failures are not.

- [ ] **Step 3: Extend the index daily backfill to 2014**

Run: `.venv/bin/python scripts/backfill_daily_indices.py --start 2014-01-01`
Expected: NIFTY and INDIA VIX report `stored>0` (only pre-2017 rows are new; idempotent).

- [ ] **Step 4: Verify coverage in the DB**

Run:
```bash
docker exec dhan-pulse-db-1 psql -U postgres -d dhanpulse -c "
SELECT count(DISTINCT stock_id) AS symbols,
       min(timestamp)::date AS first_day,
       max(timestamp)::date AS last_day,
       count(*) AS rows
FROM candles WHERE interval_minutes = 1440;"
```
Expected: ~200 symbols (+2 indices), first_day around 2013-12-31/2014-01-01 (IST midnight lands on the previous UTC day), rows ≈ 450k-550k.
(If the container/db name differs, check with `docker ps` and `.env`'s DATABASE_URL.)

- [ ] **Step 5: Commit**

```bash
.venv/bin/ruff check scripts/backfill_daily_universe.py
git add scripts/backfill_daily_universe.py
git commit -m "Backfill NIFTY 200 daily candles 2014-now (closes #50)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Swing signal rules (#51, part 1)

**Files:**
- Create: `app/strategies/swing/__init__.py`
- Create: `app/strategies/swing/signals.py`
- Test: `tests/unit/test_swing_signals.py` (new)

**Interfaces:**
- Consumes: `RSIIndicator` (`app/indicators/rsi.py`, has `period` kwarg).
- Produces (all in `app.strategies.swing.signals`):
  - `@dataclass(frozen=True) SwingRules(strategy_id: str, time_stop_days: int | None, atr_trail_mult: float | None)`
  - `PULLBACK = SwingRules("swing_pullback", 10, None)`
  - `BREAKOUT = SwingRules("swing_breakout_52w", 40, 2.0)`
  - `MOMENTUM = SwingRules("swing_momentum_rank", None, None)`
  - `pullback_signals(daily: pd.DataFrame) -> pd.DataFrame` — bool columns `entry`, `exit_signal`, aligned to `daily.index`
  - `breakout_signals(daily: pd.DataFrame) -> pd.DataFrame` — same shape
  - `momentum_signals(daily_by_symbol: dict[str, pd.DataFrame], *, top_n=20, hold_rank=40, lookback=126, skip=5) -> dict[str, pd.DataFrame]` — same shape per symbol
- Daily frames have columns `timestamp, open, high, low, close, volume` (same as candle loads elsewhere).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_swing_signals.py`:

```python
"""Tests for swing signal rules. Fixtures are hand-constructed so each rule's
firing bar is known in advance."""

import numpy as np
import pandas as pd

from app.strategies.swing.signals import (
    BREAKOUT,
    MOMENTUM,
    PULLBACK,
    breakout_signals,
    momentum_signals,
    pullback_signals,
)


def _daily(closes, volumes=None, start="2024-01-01"):
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    ts = pd.bdate_range(start, periods=n, tz="Asia/Kolkata")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": volumes if volumes is not None else np.full(n, 10_000),
        }
    )


class TestRulesConstants:
    def test_ids_and_params(self):
        assert PULLBACK.strategy_id == "swing_pullback"
        assert PULLBACK.time_stop_days == 10
        assert BREAKOUT.atr_trail_mult == 2.0
        assert MOMENTUM.time_stop_days is None


class TestPullback:
    def test_entry_fires_on_dip_in_uptrend(self):
        # 210 days rising 0.2%/day (above its 200-DMA), then 3 hard down days
        # (RSI(2) pins near 0 while price is still above the long-run mean).
        up = [100 * 1.002**i for i in range(210)]
        dip = [up[-1] * 0.99, up[-1] * 0.98, up[-1] * 0.97]
        daily = _daily(up + dip)
        sig = pullback_signals(daily)
        assert bool(sig["entry"].iloc[-1])
        assert not sig["entry"].iloc[:200].any()  # warmup: no entries

    def test_no_entry_below_200dma(self):
        down = [100 * 0.998**i for i in range(210)] + [50.0, 49.0, 48.0]
        sig = pullback_signals(_daily(down))
        assert not sig["entry"].any()

    def test_exit_signal_when_close_above_5dma(self):
        flat_then_pop = [100.0] * 20 + [110.0]
        sig = pullback_signals(_daily(flat_then_pop))
        assert bool(sig["exit_signal"].iloc[-1])


class TestBreakout:
    def test_entry_on_252d_high_with_volume(self):
        base = list(np.linspace(100, 105, 251))
        closes = base + [120.0]  # clears prior 250-day high
        volumes = [10_000] * 251 + [30_000]  # 3x the 20-day average
        sig = breakout_signals(_daily(closes, volumes))
        assert bool(sig["entry"].iloc[-1])

    def test_no_entry_without_volume_confirmation(self):
        base = list(np.linspace(100, 105, 251))
        sig = breakout_signals(_daily(base + [120.0]))  # flat volume
        assert not sig["entry"].iloc[-1]

    def test_no_exit_signal_column_fires(self):
        sig = breakout_signals(_daily(list(np.linspace(100, 120, 260))))
        assert not sig["exit_signal"].any()  # exits are trail/time only


class TestMomentum:
    def _universe(self):
        n = 140
        strong = [100 * 1.004**i for i in range(n)]   # ~+75% over window
        weak = [100 * 0.999**i for i in range(n)]
        flat = [100.0] * n
        return {
            "STRONG": _daily(strong),
            "WEAK": _daily(weak),
            "FLAT": _daily(flat),
        }

    def test_top_n_enters_on_rebalance_day_only(self):
        sigs = momentum_signals(self._universe(), top_n=1, hold_rank=2)
        strong = sigs["STRONG"]
        assert strong["entry"].any()
        # entries only on last-trading-day-of-week rows
        ts = pd.to_datetime(self._universe()["STRONG"]["timestamp"])
        week = ts.dt.isocalendar().week.to_numpy()
        is_rebalance = np.append(week[1:] != week[:-1], True)
        assert not strong.loc[~is_rebalance, "entry"].any()

    def test_weak_symbol_gets_exit_not_entry(self):
        sigs = momentum_signals(self._universe(), top_n=1, hold_rank=2)
        assert not sigs["WEAK"]["entry"].any()
        assert sigs["WEAK"]["exit_signal"].any()

    def test_shapes_align_to_each_symbol_frame(self):
        uni = self._universe()
        sigs = momentum_signals(uni)
        for sym, df in uni.items():
            assert len(sigs[sym]) == len(df)
            assert list(sigs[sym].columns) == ["entry", "exit_signal"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_swing_signals.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `app/strategies/swing/signals.py`** (and empty `__init__.py`)

```python
"""Swing signal rules — long-only, daily bars.

Pure functions: daily OHLCV in, boolean entry/exit_signal columns out.
Execution semantics (t+1 open fills, trailing stops, time stops) live in
app/research/swing_sim.py; each family's stop parameters ride along in
SwingRules. See docs/superpowers/specs/2026-07-23-swing-edge-discovery-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.indicators.rsi import RSIIndicator


@dataclass(frozen=True)
class SwingRules:
    strategy_id: str
    time_stop_days: int | None
    atr_trail_mult: float | None


PULLBACK = SwingRules("swing_pullback", time_stop_days=10, atr_trail_mult=None)
BREAKOUT = SwingRules("swing_breakout_52w", time_stop_days=40, atr_trail_mult=2.0)
MOMENTUM = SwingRules("swing_momentum_rank", time_stop_days=None, atr_trail_mult=None)


def _frame(entry: pd.Series, exit_signal: pd.Series, index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry": entry.fillna(False).astype(bool).to_numpy(),
            "exit_signal": exit_signal.fillna(False).astype(bool).to_numpy(),
        },
        index=index,
    )


def pullback_signals(daily: pd.DataFrame) -> pd.DataFrame:
    """Uptrend (close > 200-DMA) + sharp dip (RSI(2) < 10); exit close > 5-DMA."""
    close = daily["close"]
    sma200 = close.rolling(200).mean()
    rsi2 = RSIIndicator(period=2).compute(daily)
    entry = (close > sma200) & (rsi2 < 10)
    exit_signal = close > close.rolling(5).mean()
    return _frame(entry, exit_signal, daily.index)


def breakout_signals(daily: pd.DataFrame) -> pd.DataFrame:
    """New 250-day closing high on >=1.5x average volume; exits via trail/time."""
    close = daily["close"]
    prior_high = close.rolling(250).max().shift(1)
    vol_avg = daily["volume"].rolling(20).mean()
    entry = (close > prior_high) & (daily["volume"] > 1.5 * vol_avg)
    exit_signal = pd.Series(False, index=daily.index)
    return _frame(entry, exit_signal, daily.index)


def momentum_signals(
    daily_by_symbol: dict[str, pd.DataFrame],
    *,
    top_n: int = 20,
    hold_rank: int = 40,
    lookback: int = 126,
    skip: int = 5,
) -> dict[str, pd.DataFrame]:
    """Cross-sectional momentum, weekly rebalance.

    On each week's last trading day, rank the universe by lookback-return
    skipping the most recent `skip` days. Enter names ranked <= top_n; flag
    exit for held names ranked > hold_rank (or with no data).
    """
    closes = pd.DataFrame(
        {
            sym: df.set_index(pd.to_datetime(df["timestamp"]))["close"]
            for sym, df in daily_by_symbol.items()
        }
    ).sort_index()

    momentum = closes.shift(skip) / closes.shift(lookback) - 1.0
    rank = momentum.rank(axis=1, ascending=False)

    week = closes.index.isocalendar().week.to_numpy()
    is_rebalance = pd.Series(
        np.append(week[1:] != week[:-1], True), index=closes.index
    )

    entry_wide = rank.le(top_n).mul(is_rebalance, axis=0).astype(bool)
    exit_wide = (
        (rank.gt(hold_rank) | rank.isna()).mul(is_rebalance, axis=0).astype(bool)
    )

    out: dict[str, pd.DataFrame] = {}
    for sym, df in daily_by_symbol.items():
        ts = pd.to_datetime(df["timestamp"])
        out[sym] = pd.DataFrame(
            {
                # reindex with the tz-aware Timestamp values (a numpy
                # datetime64 array would drop tz and miss every row)
                "entry": entry_wide[sym].reindex(ts).fillna(False).to_numpy(),
                "exit_signal": exit_wide[sym].reindex(ts).fillna(False).to_numpy(),
            },
            index=df.index,
        )
    return out
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/pytest tests/unit/test_swing_signals.py -v`
Expected: all PASS. If a fixture doesn't fire (e.g. RSI(2) not under 10), FIX THE FIXTURE'S PRICES to genuinely satisfy the rule — never loosen the rule to please the test.

- [ ] **Step 5: Lint, type-check, commit**

```bash
.venv/bin/ruff check app/strategies/swing/ tests/unit/test_swing_signals.py
.venv/bin/mypy app/strategies/swing/
git add app/strategies/swing/ tests/unit/test_swing_signals.py
git commit -m "Add swing signal rules: pullback, 52w breakout, momentum rank (refs #51)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: Daily simulator (#51, part 2)

**Files:**
- Create: `app/research/swing_sim.py`
- Test: `tests/unit/test_swing_sim.py` (new)

**Interfaces:**
- Consumes: `SwingRules` from Task 4; `calculate_delivery_cost` from Task 1; `ATRIndicator` (`app/indicators/atr.py`).
- Produces: `simulate_symbol(daily: pd.DataFrame, signals: pd.DataFrame, rules: SwingRules, symbol: str) -> list[dict]` and `POSITION_VALUE = 50_000.0` in `app.research.swing_sim`. Each dict row has keys: `strategy_id, symbol, direction ("long"), timestamp (entry fill ts), exit_timestamp, entry_price, exit_price, holding_days, gross_return_pct, net_return_pct, exit_reason, atr_pct`.

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_swing_sim.py`:

```python
"""Tests for the daily swing simulator.

The three cheats this simulator must be immune to:
  1. same-bar fills (signal on close t filled at close t)
  2. stops filled at the stop price through a gap
  3. intraday cost model sneaking into delivery labels
"""

import numpy as np
import pandas as pd
import pytest

from app.strategies.swing.signals import SwingRules
from app.research.swing_sim import POSITION_VALUE, simulate_symbol

NO_STOPS = SwingRules("test", time_stop_days=None, atr_trail_mult=None)


def _daily(opens, closes, lows=None, start="2024-01-01"):
    n = len(closes)
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes, dtype=float)
    lows = np.asarray(lows, dtype=float) if lows is not None else np.minimum(opens, closes) - 0.5
    highs = np.maximum(opens, closes) + 0.5
    return pd.DataFrame(
        {
            "timestamp": pd.bdate_range(start, periods=n, tz="Asia/Kolkata"),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 10_000),
        }
    )


def _signals(n, entries=(), exits=()):
    entry = np.zeros(n, dtype=bool)
    exit_ = np.zeros(n, dtype=bool)
    entry[list(entries)] = True
    exit_[list(exits)] = True
    return pd.DataFrame({"entry": entry, "exit_signal": exit_})


class TestFills:
    def test_entry_fills_next_open_not_signal_close(self):
        daily = _daily(opens=[100, 105, 106, 107], closes=[101, 105.5, 106.5, 107.5])
        trades = simulate_symbol(daily, _signals(4, entries=[0], exits=[2]), NO_STOPS, "X")
        assert len(trades) == 1
        assert trades[0]["entry_price"] == 105.0        # open of t+1, NOT close 101
        assert trades[0]["exit_price"] == 107.0         # exit signal day 2 -> open of day 3
        assert trades[0]["exit_reason"] == "signal"

    def test_no_reentry_while_holding(self):
        daily = _daily(opens=[100] * 6, closes=[100] * 6)
        trades = simulate_symbol(daily, _signals(6, entries=[0, 1, 2], exits=[4]), NO_STOPS, "X")
        assert len(trades) == 1

    def test_open_position_closed_at_last_close(self):
        daily = _daily(opens=[100, 102, 103], closes=[101, 102.5, 110])
        trades = simulate_symbol(daily, _signals(3, entries=[0]), NO_STOPS, "X")
        assert trades[0]["exit_price"] == 110.0
        assert trades[0]["exit_reason"] == "end_of_data"


class TestTimeStop:
    def test_exits_after_n_days_held(self):
        rules = SwingRules("test", time_stop_days=2, atr_trail_mult=None)
        daily = _daily(opens=[100, 100, 100, 100, 130, 140], closes=[100] * 6)
        trades = simulate_symbol(daily, _signals(6, entries=[0]), rules, "X")
        # fill day 1; held 2 days at close of day 3 -> exit open day 4 = 130
        assert trades[0]["exit_price"] == 130.0
        assert trades[0]["exit_reason"] == "time"
        assert trades[0]["holding_days"] == 3


class TestTrailingStop:
    def _trending_daily(self):
        # 30 warm bars for ATR, then entry, rise, and a crash through the trail.
        n = 40
        opens = np.full(n, 100.0)
        closes = np.full(n, 100.0)
        lows = np.full(n, 99.0)
        closes[32:36] = [110, 115, 118, 120]   # run-up while holding
        opens[32:36] = [109, 114, 117, 119]
        lows[32:36] = [108, 113, 116, 118]
        opens[36] = 119.0
        closes[36] = 100.0
        lows[36] = 99.0                        # crashes through the trail
        return _daily(opens, closes, lows)

    def test_intraday_hit_fills_at_trail_level(self):
        rules = SwingRules("test", time_stop_days=None, atr_trail_mult=2.0)
        daily = self._trending_daily()
        trades = simulate_symbol(daily, _signals(40, entries=[30]), rules, "X")
        assert trades[0]["exit_reason"] == "trail"
        # trail = highest close since entry - 2*ATR(prev day); must be < 119
        assert trades[0]["exit_price"] < 119.0

    def test_gap_through_trail_fills_at_open(self):
        rules = SwingRules("test", time_stop_days=None, atr_trail_mult=2.0)
        daily = self._trending_daily()
        daily.loc[36, "open"] = 90.0           # gaps far below any trail level
        daily.loc[36, "low"] = 89.0
        trades = simulate_symbol(daily, _signals(40, entries=[30]), rules, "X")
        assert trades[0]["exit_reason"] == "trail_gap"
        assert trades[0]["exit_price"] == 90.0  # actual open, not the trail price


class TestCosts:
    def test_net_return_uses_delivery_costs(self):
        # flat trade: gross 0, net == -delivery cost (~0.26% at 50k), NOT ~0.08% intraday
        daily = _daily(opens=[100, 100, 100, 100], closes=[100] * 4)
        trades = simulate_symbol(daily, _signals(4, entries=[0], exits=[1]), NO_STOPS, "X")
        assert trades[0]["gross_return_pct"] == pytest.approx(0.0)
        assert trades[0]["net_return_pct"] == pytest.approx(-0.26, abs=0.02)

    def test_row_schema(self):
        daily = _daily(opens=[100, 100, 100, 100], closes=[100] * 4)
        row = simulate_symbol(daily, _signals(4, entries=[0], exits=[1]), NO_STOPS, "X")[0]
        assert row["strategy_id"] == "test"
        assert row["symbol"] == "X"
        assert row["direction"] == "long"
        for key in ("timestamp", "exit_timestamp", "holding_days", "atr_pct"):
            assert key in row
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_swing_sim.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `app/research/swing_sim.py`**

```python
"""Daily-bar swing trade simulator for the Edge Discovery Lab.

Execution semantics (the part most swing backtests cheat on):
- A signal computed on day t's close fills at day t+1's OPEN — never same-bar.
- Trailing stops are evaluated with data through t-1 and checked against day
  t's open/low: a gap through the stop fills at the actual open, not the
  stop price.
- Every trade is labeled with DELIVERY costs (calculate_delivery_cost), at a
  nominal POSITION_VALUE per position (sizing is out of scope; the nominal
  converts flat DP charges into percentage terms).
"""

from __future__ import annotations

import pandas as pd

from app.indicators.atr import ATRIndicator
from app.labels.cost_model import calculate_delivery_cost
from app.strategies.swing.signals import SwingRules

POSITION_VALUE = 50_000.0


def _net_return_pct(gross_pct: float, entry_price: float) -> float:
    quantity = max(1, int(POSITION_VALUE // entry_price))
    cost = calculate_delivery_cost(entry_price, quantity)
    return round(gross_pct - cost.total_pct, 4)


def simulate_symbol(
    daily: pd.DataFrame,
    signals: pd.DataFrame,
    rules: SwingRules,
    symbol: str,
) -> list[dict]:
    """Run one symbol's daily frame through the entry/exit state machine."""
    n = len(daily)
    opens = daily["open"].to_numpy(dtype=float)
    lows = daily["low"].to_numpy(dtype=float)
    closes = daily["close"].to_numpy(dtype=float)
    stamps = pd.to_datetime(daily["timestamp"]).to_numpy()
    entry_sig = signals["entry"].to_numpy(dtype=bool)
    exit_sig = signals["exit_signal"].to_numpy(dtype=bool)
    atr = ATRIndicator().compute(daily).to_numpy(dtype=float)

    trades: list[dict] = []
    entry_pending = False
    in_pos = False
    exit_pending = ""  # "" | "signal" | "time"
    entry_i = -1
    entry_price = 0.0
    highest_close = 0.0

    def close_trade(i: int, price: float, reason: str) -> None:
        nonlocal in_pos, exit_pending, entry_pending
        gross = (price - entry_price) / entry_price * 100
        trades.append(
            {
                "strategy_id": rules.strategy_id,
                "symbol": symbol,
                "direction": "long",
                "timestamp": stamps[entry_i],
                "exit_timestamp": stamps[i],
                "entry_price": round(entry_price, 4),
                "exit_price": round(price, 4),
                "holding_days": i - entry_i,
                "gross_return_pct": round(gross, 4),
                "net_return_pct": _net_return_pct(gross, entry_price),
                "exit_reason": reason,
                "atr_pct": round(atr[entry_i] / entry_price * 100, 4)
                if atr[entry_i] == atr[entry_i]
                else float("nan"),
            }
        )
        in_pos = False
        exit_pending = ""
        entry_pending = False

    for i in range(n):
        if in_pos:
            # 1) exits queued on yesterday's close fill at today's open
            if exit_pending:
                close_trade(i, opens[i], exit_pending)
            else:
                # 2) trailing stop vs today's open/low (trail uses data thru i-1)
                if rules.atr_trail_mult is not None and i > 0 and atr[i - 1] == atr[i - 1]:
                    trail = highest_close - rules.atr_trail_mult * atr[i - 1]
                    if opens[i] <= trail:
                        close_trade(i, opens[i], "trail_gap")
                    elif lows[i] <= trail:
                        close_trade(i, trail, "trail")
            if in_pos:
                highest_close = max(highest_close, closes[i])
                # 3) end-of-day: queue exits for tomorrow's open
                if exit_sig[i]:
                    exit_pending = "signal"
                elif (
                    rules.time_stop_days is not None
                    and i - entry_i >= rules.time_stop_days
                ):
                    exit_pending = "time"
        elif entry_pending:
            entry_pending = False
            in_pos = True
            entry_i = i
            entry_price = opens[i]
            highest_close = closes[i]
            if exit_sig[i]:
                exit_pending = "signal"

        if not in_pos and not entry_pending and entry_sig[i]:
            entry_pending = True

    if in_pos:
        close_trade(n - 1, closes[n - 1], "end_of_data")

    return trades
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/pytest tests/unit/test_swing_sim.py tests/unit/test_swing_signals.py -v`
Expected: all PASS. Walk each failing case by hand against the docstring semantics before touching the implementation — the tests encode the no-look-ahead contract.

- [ ] **Step 5: Lint, type-check, commit**

```bash
.venv/bin/ruff check app/research/swing_sim.py tests/unit/test_swing_sim.py
.venv/bin/mypy app/research/swing_sim.py
git add app/research/swing_sim.py tests/unit/test_swing_sim.py
git commit -m "Add daily swing simulator with t+1-open fills and gap-aware stops (closes #51)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: Shared regime loader + swing lab CLI (#52, part 1)

**Files:**
- Create: `app/research/lab_data.py` (move `_daily_close_series` + `load_regime_calendar` + `DAILY_INTERVAL` out of `scripts/edge_discovery.py`)
- Modify: `scripts/edge_discovery.py` (import the moved functions; delete local copies)
- Create: `scripts/swing_edge_discovery.py`

**Interfaces:**
- Consumes: everything from Tasks 1-5; `build_edge_report`, `EdgeReportConfig` (`app/research/edge_report.py`); `build_regime_calendar` (`app/backtesting/regime.py`); `CandleRepository`, `StockRepository`.
- Produces: `app.research.lab_data.load_regime_calendar(start, end, interval) -> pd.Series | None` and `daily_close_series(df) -> pd.Series` (public name, no underscore); runnable `scripts/swing_edge_discovery.py` with `--dump PATH` option.

- [ ] **Step 1: Extract the regime loader**

Create `app/research/lab_data.py` containing `DAILY_INTERVAL = 1440`, `daily_close_series` (body of `_daily_close_series` verbatim from `scripts/edge_discovery.py`), a module-private `_load_symbol_candles` (copy from the script), and `load_regime_calendar` (body verbatim, with `NIFTY_SYMBOL = "NIFTY"`, `VIX_SYMBOL = "INDIA VIX"` constants). Then edit `scripts/edge_discovery.py` to `from app.research.lab_data import load_regime_calendar` and delete its local copies (keep its other functions untouched).

- [ ] **Step 2: Verify nothing broke**

Run: `.venv/bin/pytest tests/unit -q` and `.venv/bin/ruff check app/research/lab_data.py scripts/edge_discovery.py`
Expected: full suite passes (607+ tests); the edge-discovery script imports cleanly: `.venv/bin/python -c "import scripts.edge_discovery" || .venv/bin/python scripts/edge_discovery.py --help`

- [ ] **Step 3: Write `scripts/swing_edge_discovery.py`**

```python
"""CLI: swing Edge Discovery — 3-family long-only catalog on daily bars (#52).

Loads daily (1440) candles for all active equities, generates pullback /
breakout / momentum signals, simulates with delivery costs, enriches with
regime + vol tercile + holding bucket, and builds the edge report.

Decision bar (pre-registered in the design spec): ROBUST requires
ci_low > +0.15%/trade — the margin covers survivorship bias from using
today's NIFTY 200 membership.

Run: .venv/bin/python scripts/swing_edge_discovery.py --dump /path/swing_trades.parquet
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime

import pandas as pd
import structlog

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import select  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.models.stock import StockModel  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.edge_report import (  # noqa: E402
    EdgeReport,
    EdgeReportConfig,
    build_edge_report,
)
from app.research.lab_data import (  # noqa: E402
    DAILY_INTERVAL,
    load_regime_calendar,
)
from app.research.swing_sim import simulate_symbol  # noqa: E402
from app.strategies.swing.signals import (  # noqa: E402
    BREAKOUT,
    MOMENTUM,
    PULLBACK,
    breakout_signals,
    momentum_signals,
    pullback_signals,
)

logger = structlog.get_logger(__name__)

DIMENSIONS: list[str | list[str]] = [
    "strategy_id",
    "regime",
    "vol_tercile",
    "holding_bucket",
    ["strategy_id", "regime"],
    ["strategy_id", "vol_tercile"],
    ["strategy_id", "holding_bucket"],
    ["strategy_id", "year"],
]

SURVIVORSHIP_FLOOR_PCT = 0.15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime(2014, 1, 1, tzinfo=IST),
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.now(IST),
    )
    parser.add_argument("--symbols", type=lambda s: s.split(","), default=None,
                        help="Optional comma-separated subset (smoke runs)")
    parser.add_argument("--dump", type=str, default=None,
                        help="Write the trade table to this parquet path")
    parser.add_argument("--top", type=int, default=40)
    return parser.parse_args()


async def load_daily_frames(
    start: datetime, end: datetime, only: list[str] | None
) -> dict[str, pd.DataFrame]:
    factory = _get_session_factory()
    frames: dict[str, pd.DataFrame] = {}
    async with factory() as session:
        result = await session.execute(
            select(StockModel)
            .where(StockModel.is_index.is_(False), StockModel.is_active.is_(True))
            .order_by(StockModel.symbol)
        )
        stocks = list(result.scalars())
        candle_repo = CandleRepository(session)
        for stock in stocks:
            if only and stock.symbol not in only:
                continue
            candles = await candle_repo.get_range(
                str(stock.id), start, end, interval_minutes=DAILY_INTERVAL
            )
            if len(candles) < 260:  # need a year of history for the rules
                continue
            frames[stock.symbol] = pd.DataFrame(
                {
                    "timestamp": [c.timestamp for c in candles],
                    "open": [float(c.open) for c in candles],
                    "high": [float(c.high) for c in candles],
                    "low": [float(c.low) for c in candles],
                    "close": [float(c.close) for c in candles],
                    "volume": [int(c.volume) for c in candles],
                }
            )
    return frames


def run_catalog(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict] = []
    momentum = momentum_signals(frames)
    for symbol, daily in frames.items():
        rows += simulate_symbol(daily, pullback_signals(daily), PULLBACK, symbol)
        rows += simulate_symbol(daily, breakout_signals(daily), BREAKOUT, symbol)
        rows += simulate_symbol(daily, momentum[symbol], MOMENTUM, symbol)
    return pd.DataFrame(rows)


def enrich(table: pd.DataFrame, regime_calendar: pd.Series | None) -> pd.DataFrame:
    ts = pd.to_datetime(table["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    table = table.copy()
    table["year"] = ts.dt.year
    if regime_calendar is not None:
        dates = ts.dt.normalize().dt.tz_localize(None)
        table["regime"] = dates.map(regime_calendar).fillna("unknown").astype(str)
    else:
        table["regime"] = "unknown"
    table["vol_tercile"] = pd.qcut(
        table["atr_pct"], q=3, labels=["low", "mid", "high"], duplicates="drop"
    )
    table["holding_bucket"] = pd.cut(
        table["holding_days"],
        bins=[0, 3, 10, 10_000],
        labels=["1-3d", "4-10d", "11d+"],
    )
    return table


def print_report(report: EdgeReport, table: pd.DataFrame, top: int) -> None:
    print()
    print("=" * 96)
    print("SWING EDGE DISCOVERY (#52) — net-of-delivery-cost expectancy by slice")
    print(f"  trades: {len(table):>7}   floor: ci_low > +{SURVIVORSHIP_FLOOR_PCT}% (survivorship margin)")
    print("-" * 96)
    print(
        f"  {'dimension':<26} {'slice':<28} {'n':>6} "
        f"{'win%':>6} {'mean%':>8} {'ci_low':>8} {'recent':>8}  flag"
    )
    print("-" * 96)
    for s in report.slices[:top]:
        key = s.key if not isinstance(s.key, tuple) else "/".join(map(str, s.key))
        print(
            f"  {s.dimension:<26} {str(key):<28} {s.full.n_trades:>6} "
            f"{s.full.win_rate * 100:>5.1f}% {s.full.mean_net_return_pct:>7.3f}% "
            f"{s.full.ci_low:>7.3f}% {s.recent.mean_net_return_pct:>7.3f}%  {s.flag.value.upper()}"
        )
    print("-" * 96)
    print(f"  VERDICT: {report.verdict.value.upper()}")
    print("=" * 96)


async def main() -> None:
    args = parse_args()
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")

    try:
        frames = await load_daily_frames(args.start, args.end, args.symbols)
        print(f"Loaded daily frames for {len(frames)} symbols")
        table = run_catalog(frames)
        if table.empty:
            raise SystemExit("No trades generated — check backfill + rules")
        calendar = await load_regime_calendar(args.start, args.end, DAILY_INTERVAL)
        table = enrich(table, calendar)
        if args.dump:
            table.to_parquet(args.dump, index=False)
            print(f"Dumped {len(table)} trades -> {args.dump}")
        report = build_edge_report(
            table,
            recent_split_date=_recent_split(table),
            dimensions=DIMENSIONS,
            config=EdgeReportConfig(
                min_trades=50, cost_floor_pct=SURVIVORSHIP_FLOOR_PCT
            ),
        )
        print_report(report, table, args.top)
    finally:
        await close_engine()


def _recent_split(table: pd.DataFrame) -> pd.Timestamp:
    ts = pd.to_datetime(table["timestamp"])
    return ts.min() + (ts.max() - ts.min()) * 0.8


if __name__ == "__main__":
    asyncio.run(main())
```

NOTE — verify `CandleRepository.get_range`'s real signature before running (open `app/db/repositories/candle.py`); `scripts/edge_discovery.py`'s `_load_symbol_candles` shows the working call shape. Adjust the call in `load_daily_frames` to match, and check whether the regime calendar's index is tz-naive IST dates (match what `enrich` produces — compare against how `scripts/edge_discovery.py` maps regimes onto signals and copy that exact convention).

- [ ] **Step 4: Lint + commit**

```bash
.venv/bin/ruff check app/research/lab_data.py scripts/swing_edge_discovery.py scripts/edge_discovery.py
git add app/research/lab_data.py scripts/swing_edge_discovery.py scripts/edge_discovery.py
git commit -m "Add swing edge discovery CLI + shared regime loader (refs #52)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: Smoke check, full run, verdict (#52, part 2)

**Files:**
- Modify: `app/research/FINDINGS.md` (append verdict section)

**Interfaces:**
- Consumes: everything above.
- Produces: the swing catalog's verdict, recorded and committed.

- [ ] **Step 1: REAL-DATA SMOKE CHECK (gate — do not skip)**

This is the cumulative-VWAP lesson: unit tests on synthetic frames cannot catch a semantically wrong rule that is internally consistent.

Run: `.venv/bin/python scripts/swing_edge_discovery.py --symbols RELIANCE,TCS,INFY --dump $CLAUDE_JOB_DIR/tmp/swing_smoke.parquet`

Then hand-verify, in a scratch python session, for 3 sampled trades per strategy:
- pullback: on the entry-signal day (fill day minus 1), confirm from the raw candles that close > 200-day mean AND RSI(2) < 10 (recompute RSI by hand from the last few closes).
- breakout: confirm entry-day close exceeds the max close of the prior 250 sessions and volume > 1.5x the 20-day mean.
- momentum: confirm the fill follows a Friday (or last-trading-day-of-week) signal and the symbol's 126d-skip-5 return ranks in the top N among loaded symbols.
- all: `entry_price` equals the NEXT session's open in the DB, entry timestamps convert to IST trading days, no trade's `holding_days` is 0.

- [ ] **Step 2: Frame-length insensitivity check**

Run the same 3 symbols with `--start 2022-01-01` and diff overlapping trades (entry/exit timestamps + prices) against the full-history dump for entries from 2023 onward (after all warmups). They must be IDENTICAL for pullback/breakout. (Momentum ranks legitimately differ — universe composition changes with the window — so compare only the per-symbol strategies here.) Any difference in pullback/breakout = look-ahead or state leakage: STOP and root-cause before the full run.

- [ ] **Step 3: Full run (background)**

Run: `.venv/bin/python scripts/swing_edge_discovery.py --dump $CLAUDE_JOB_DIR/tmp/swing_trades_full.parquet > $CLAUDE_JOB_DIR/tmp/swing_report.txt 2>&1` in background. Expected runtime: minutes (daily bars, ~200 symbols). If memory becomes an issue, wrap with `ulimit -v 8000000` — but at this scale it should not.

- [ ] **Step 4: Interrogate any positive slice before believing it**

For every ROBUST or FRAGILE slice: median trade, top-3-winner PnL concentration, mean without top-3, per-symbol and per-year breakdown (the first "edge" in this project died to exactly these checks — outliers, then a broken indicator). A ROBUST slice resting on <10 symbols or 2 quarters is NOT robust regardless of its CI.

- [ ] **Step 5: Record verdict in FINDINGS.md + commit**

Append a dated section to `app/research/FINDINGS.md`: catalog + parameters, data span, trade counts per family, the report table, interrogation results, survivorship-bias caveat, and the decision per the pre-registered rule (ROBUST → adapt #36 replay harness next; NONE after the one allowed variant round → catalog dead, reassess).

```bash
git add app/research/FINDINGS.md
git commit -m "Record swing catalog edge verdict (closes #52)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

- [ ] **Step 6: Push branch, open PR, update memory**

Push `phase-9/swing-edge-lab`, open a PR to main referencing #50-#53, and update the `edge_discovery_pivot` memory file with the swing verdict.
