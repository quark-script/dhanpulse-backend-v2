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
from typing import TYPE_CHECKING

import pandas as pd
import structlog

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
logging.getLogger("app.indicators").setLevel(logging.WARNING)

from sqlalchemy import select  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.models.stock import StockModel  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.edge_report import (  # noqa: E402
    EdgeReportConfig,
    build_edge_report,
)
from app.research.lab_data import (  # noqa: E402
    DAILY_INTERVAL,
    load_regime_calendar,
    load_symbol_candles,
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

if TYPE_CHECKING:
    from app.research.edge_report import EdgeReport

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
    parser.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=None,
        help="Optional comma-separated subset (smoke runs)",
    )
    parser.add_argument(
        "--dump",
        type=str,
        default=None,
        help="Write the trade table to this parquet path",
    )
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
            df = await load_symbol_candles(
                candle_repo, str(stock.id), start, end, DAILY_INTERVAL
            )
            if len(df) < 260:  # need a year of history for the rules
                continue
            frames[stock.symbol] = df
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
    """Attach regime / vol tercile / holding bucket / year to each trade.

    Entry timestamps are tz-aware UTC; daily candles anchor at IST midnight
    (= previous UTC day), so the IST conversion is REQUIRED before taking
    calendar dates — .dt.date on the raw UTC stamp lands on the wrong day.
    """
    table = table.copy()
    ts = pd.to_datetime(table["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    table["year"] = ts.dt.year
    if regime_calendar is not None:
        days = ts.dt.date
        table["regime"] = days.map(
            lambda d: str(regime_calendar.get(d)) if regime_calendar.get(d) is not None else "unknown"
        )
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


def _default_recent_split(table: pd.DataFrame) -> pd.Timestamp:
    ts = pd.to_datetime(table["timestamp"])
    lo, hi = ts.min(), ts.max()
    return lo + (hi - lo) * 0.8


def print_report(report: EdgeReport, table: pd.DataFrame, top: int) -> None:
    print()
    print("=" * 96)
    print("SWING EDGE DISCOVERY (#52) — net-of-delivery-cost expectancy by slice")
    print(
        f"  trades: {len(table):>7}   floor: ci_low > "
        f"+{SURVIVORSHIP_FLOOR_PCT}% (survivorship margin)"
    )
    print("-" * 96)
    print(
        f"  {'dimension':<26} {'slice':<28} {'n':>6} "
        f"{'win%':>6} {'mean%':>8} {'ci_low':>8} {'recent':>8}  flag"
    )
    print("-" * 96)
    for s in report.slices[:top]:
        key = s.key if not isinstance(s.key, tuple) else "/".join(map(str, s.key))
        print(
            f"  {s.dimension:<26} {key!s:<28} {s.full.n_trades:>6} "
            f"{s.full.win_rate:>6.1%} {s.full.mean_net_return_pct:>8.3f} "
            f"{s.full.ci_low:>8.3f} {s.recent.mean_net_return_pct:>8.3f}  "
            f"{s.flag.value.upper()}"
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
        print(
            "Simulated trades:",
            table.groupby("strategy_id").size().to_dict(),
        )
        calendar = await load_regime_calendar(args.start, args.end, DAILY_INTERVAL)
        table = enrich(table, calendar)
        if args.dump:
            table.to_parquet(args.dump, index=False)
            print(f"Dumped {len(table)} trades -> {args.dump}")
        report = build_edge_report(
            table,
            recent_split_date=_default_recent_split(table),
            dimensions=DIMENSIONS,
            config=EdgeReportConfig(
                min_trades=50, cost_floor_pct=SURVIVORSHIP_FLOOR_PCT
            ),
        )
        print_report(report, table, args.top)
    finally:
        await close_engine()


if __name__ == "__main__":
    asyncio.run(main())
