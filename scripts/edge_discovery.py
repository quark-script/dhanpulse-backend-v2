"""CLI: Edge Discovery Lab — where is net-of-cost expectancy positive? (#48)

Runs all four catalog strategies over the backfilled candle universe, builds the
meta-labeled signal table, enriches it with regime / time-of-day / volatility
tercile (and optional ML score), then reports per-slice expectancy on the full
window AND a recent window so decay is visible. Prints a ranked table of edge
pockets and a headline verdict.

This is pure offline research — it does not trade. Its verdict decides the next
project (see docs/superpowers/specs/2026-06-30-edge-discovery-lab-design.md).

Example:
  uv run python scripts/edge_discovery.py \
    --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK \
    --start 2024-04-22 --end 2026-04-20
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import pandas as pd
import structlog

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
logging.getLogger("app.strategies").setLevel(logging.WARNING)
logging.getLogger("app.backtesting").setLevel(logging.WARNING)
logging.getLogger("app.indicators").setLevel(logging.WARNING)
logging.getLogger("app.features").setLevel(logging.WARNING)

from app.backtesting.comparison import build_default_catalog  # noqa: E402
from app.backtesting.regime import build_regime_calendar  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.edge_report import (  # noqa: E402
    EdgeReportConfig,
    build_edge_report,
)
from app.research.signal_outcomes import build_signal_outcomes  # noqa: E402

if TYPE_CHECKING:
    from app.research.edge_report import EdgeReport

logger = structlog.get_logger(__name__)

NIFTY_SYMBOL = "NIFTY"
VIX_SYMBOL = "INDIA VIX"

# Dimensions surveyed. Single keys plus a few strategy-conditioned combos —
# "which strategy works in which regime / time-of-day".
DIMENSIONS: list[str | list[str]] = [
    "strategy_id",
    "regime",
    "tod_bucket",
    "vol_tercile",
    "direction",
    ["strategy_id", "regime"],
    ["strategy_id", "tod_bucket"],
    ["strategy_id", "vol_tercile"],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_end = datetime.now(IST).date()
    default_start = default_end - timedelta(days=365 * 2)

    parser.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"],
        help="Comma-separated symbols (default: top 5 NIFTY)",
    )
    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_start, datetime.min.time(), tzinfo=IST),
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_end, datetime.min.time(), tzinfo=IST),
    )
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument(
        "--recent-split",
        type=lambda s: pd.Timestamp(s, tz=IST),
        default=None,
        help="Old/recent boundary YYYY-MM-DD (default: last 20%% of window)",
    )
    parser.add_argument("--min-trades", type=int, default=30)
    parser.add_argument("--recent-min-trades", type=int, default=10)
    parser.add_argument(
        "--cost-floor-pct",
        type=float,
        default=0.0,
        help="Net expectancy floor a pocket must clear (returns are already "
        "net of costs, so 0.0 means any positive edge)",
    )
    parser.add_argument("--top", type=int, default=25, help="Rows to print")
    parser.add_argument(
        "--dump-table",
        type=str,
        default=None,
        help="Optional path to persist the enriched signal table (parquet) "
        "for offline pocket interrogation",
    )
    return parser.parse_args()


async def _load_symbol_candles(
    candle_repo: CandleRepository,
    stock_id: str,
    start: datetime,
    end: datetime,
    interval: int,
) -> pd.DataFrame:
    candles = await candle_repo.find_by_range(
        stock_id=stock_id, start=start, end=end, interval_minutes=interval
    )
    if not candles:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "timestamp": c.timestamp,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
            }
            for c in candles
        ]
    )


async def load_candles(
    symbols: list[str], start: datetime, end: datetime, interval: int
) -> dict[str, pd.DataFrame]:
    factory = _get_session_factory()
    out: dict[str, pd.DataFrame] = {}
    async with factory() as session:
        stock_repo = StockRepository(session)
        candle_repo = CandleRepository(session)
        for symbol in symbols:
            stock = await stock_repo.find_by_symbol(symbol)
            if stock is None:
                logger.warning("symbol_not_in_db", symbol=symbol)
                continue
            df = await _load_symbol_candles(
                candle_repo, str(stock.id), start, end, interval
            )
            if df.empty:
                logger.warning("no_candles", symbol=symbol)
                continue
            out[symbol] = df
            logger.info("loaded", symbol=symbol, rows=len(df))
    return out


DAILY_INTERVAL = 1440


def _daily_close_series(df: pd.DataFrame) -> pd.Series:
    """Collapse candles to one close per IST calendar day.

    DB timestamps are tz-aware UTC. Daily (1440) candles anchor at IST
    midnight — which is the *previous* day in UTC — so the IST conversion
    is required to land closes on the right trading day. (5-min bars fall
    inside market hours where UTC and IST dates coincide, so this is a
    no-op for them.)
    """
    idx = pd.to_datetime(df["timestamp"])
    if idx.dt.tz is not None:
        idx = idx.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return (
        df.set_index(idx)["close"]
        .resample("1D")
        .last()
        .dropna()
    )


async def load_regime_calendar(
    start: datetime, end: datetime, interval: int
) -> pd.Series | None:
    """Build the daily regime calendar; None if index data is missing.

    Prefers daily (interval 1440) index candles — Dhan serves those back
    to ~2014, vs ~Aug-2021 for 5-min INDIA VIX — and falls back to
    resampling the strategy-interval candles where daily rows are absent.
    """
    factory = _get_session_factory()
    async with factory() as session:
        stock_repo = StockRepository(session)
        candle_repo = CandleRepository(session)
        daily: dict[str, pd.Series] = {}
        for symbol in (NIFTY_SYMBOL, VIX_SYMBOL):
            stock = await stock_repo.find_by_symbol(symbol)
            if stock is None:
                logger.warning("index_missing", symbol=symbol)
                return None
            df_daily = await _load_symbol_candles(
                candle_repo, str(stock.id), start, end, DAILY_INTERVAL
            )
            df_intra = await _load_symbol_candles(
                candle_repo, str(stock.id), start, end, interval
            )
            parts = [
                _daily_close_series(df) for df in (df_daily, df_intra)
                if not df.empty
            ]
            if not parts:
                logger.warning("index_no_candles", symbol=symbol)
                return None
            # Daily candle wins where both exist (keep="first").
            merged = pd.concat(parts)
            merged = merged[~merged.index.duplicated(keep="first")].sort_index()
            daily[symbol] = merged
    return build_regime_calendar(daily[NIFTY_SYMBOL], daily[VIX_SYMBOL])


def _default_recent_split(table: pd.DataFrame) -> pd.Timestamp:
    ts = pd.to_datetime(table["timestamp"])
    lo, hi = ts.min(), ts.max()
    return lo + (hi - lo) * 0.8


def print_report(report: EdgeReport, table: pd.DataFrame, top: int) -> None:
    print()
    print("=" * 92)
    print("EDGE DISCOVERY LAB (#48) — net-of-cost expectancy by slice")
    print("=" * 92)
    print(f"  signals: {len(table):>6}   dimensions surveyed: {len(DIMENSIONS)}")
    print("-" * 92)
    header = (
        f"  {'dimension':<22} {'slice':<26} {'n':>5} "
        f"{'win%':>6} {'meanR%':>8} {'ci_low':>8} {'recent':>8}  flag"
    )
    print(header)
    print("-" * 92)
    for s in report.slices[:top]:
        key = s.key if not isinstance(s.key, tuple) else "/".join(map(str, s.key))
        print(
            f"  {s.dimension:<22} {key!s:<26} {s.full.n_trades:>5} "
            f"{s.full.win_rate:>6.1%} {s.full.mean_net_return_pct:>8.3f} "
            f"{s.full.ci_low:>8.3f} {s.recent.mean_net_return_pct:>8.3f}  "
            f"{s.flag.value.upper()}"
        )
    print("-" * 92)
    print(f"  VERDICT: {report.verdict.value.upper()}")
    print("=" * 92)


async def main() -> None:
    setup_logging()
    set_correlation_id()
    args = parse_args()

    candles = await load_candles(args.symbols, args.start, args.end, args.interval)
    if not candles:
        print("No candles loaded — nothing to analyze.")
        await close_engine()
        return

    regime_calendar = await load_regime_calendar(
        args.start, args.end, args.interval
    )
    await close_engine()

    catalog = build_default_catalog()
    strategies = [catalog.get(sid) for sid in catalog.list_ids()]

    table = build_signal_outcomes(
        candles, strategies=strategies, regime_calendar=regime_calendar
    )
    if table.empty:
        print("No signals produced — nothing to analyze.")
        return

    if args.dump_table:
        table.to_parquet(args.dump_table)
        print(f"  dumped enriched table -> {args.dump_table} ({len(table)} rows)")

    split = args.recent_split or _default_recent_split(table)
    report = build_edge_report(
        table,
        recent_split_date=split,
        dimensions=DIMENSIONS,
        config=EdgeReportConfig(
            min_trades=args.min_trades,
            recent_min_trades=args.recent_min_trades,
            cost_floor_pct=args.cost_floor_pct,
        ),
    )
    print(f"\n  recent-window split: {pd.Timestamp(split).date()}")
    print_report(report, table, args.top)


if __name__ == "__main__":
    asyncio.run(main())
