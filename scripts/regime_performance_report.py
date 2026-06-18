"""CLI: regime-attributed backtest performance report (issue #31).

Backtests the default strategy catalog across the given symbols, builds
a daily market-regime calendar from NIFTY 50 trend + India VIX level,
and reports per-regime and per-expiry-week performance for each
strategy — bull/bear/volatile/range-bound, and expiry-week vs
non-expiry-week.

Data-coverage note: issue #31 asks to "test across 2020-2026 data", but
the DB only has Dhan-backfilled history from 2024-04-22 onward (Dhan's
historical API limit) — see project memory on the Phase 1 backfill.
This script reports over whatever --start/--end range is actually
backfilled; it can't manufacture pre-2024 history.

Example:
  uv run python scripts/regime_performance_report.py \
    --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK \
    --start 2024-04-22 --end 2026-04-20
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import pandas as pd
import structlog

if TYPE_CHECKING:
    from app.backtesting.engine import BacktestMetrics, BacktestTrade

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
logging.getLogger("app.strategies").setLevel(logging.WARNING)
logging.getLogger("app.backtesting").setLevel(logging.WARNING)

from app.backtesting.comparison import StrategyComparator, build_default_catalog  # noqa: E402
from app.backtesting.regime import (  # noqa: E402
    RegimeConfig,
    attribute_by_expiry_week,
    attribute_by_regime,
    build_regime_calendar,
)
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402

logger = structlog.get_logger(__name__)

NIFTY_SYMBOL = "NIFTY"
VIX_SYMBOL = "INDIA VIX"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_end = datetime.now(IST).date()
    default_start = default_end - timedelta(days=365 * 2)

    parser.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"],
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
        "--trend-window-days",
        type=int,
        default=20,
        help="Trailing days for the NIFTY trend return (default: 20)",
    )
    parser.add_argument("--bull-threshold-pct", type=float, default=3.0)
    parser.add_argument("--bear-threshold-pct", type=float, default=-3.0)
    return parser.parse_args()


async def _load_symbol_candles(
    candle_repo: CandleRepository, stock_id: str, start: datetime, end: datetime, interval: int
) -> pd.DataFrame:
    candles = await candle_repo.find_by_range(
        stock_id=stock_id, start=start, end=end, interval_minutes=interval
    )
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
            df = await _load_symbol_candles(candle_repo, str(stock.id), start, end, interval)
            if df.empty:
                logger.warning("no_candles", symbol=symbol)
                continue
            out[symbol] = df
            logger.info("loaded", symbol=symbol, rows=len(df))
    return out


async def load_index_daily_close(
    symbol: str, start: datetime, end: datetime, interval: int
) -> pd.Series:
    """Load intraday candles for an index symbol and resample to daily close."""
    factory = _get_session_factory()
    async with factory() as session:
        stock_repo = StockRepository(session)
        candle_repo = CandleRepository(session)
        stock = await stock_repo.find_by_symbol(symbol)
        if stock is None:
            raise SystemExit(f"Index symbol '{symbol}' not found in stocks table")
        df = await _load_symbol_candles(candle_repo, str(stock.id), start, end, interval)
    if df.empty:
        raise SystemExit(f"No candles for index symbol '{symbol}'")
    daily = (
        df.set_index(pd.to_datetime(df["timestamp"]))["close"]
        .resample("1D")
        .last()
        .dropna()
    )
    return daily


def _print_regime_table(buckets: dict[str, BacktestMetrics], title: str) -> None:
    print()
    print("-" * 90)
    print(title)
    print("-" * 90)
    rows = []
    for name, metrics in buckets.items():
        rows.append(
            {
                "bucket": name,
                "trades": metrics.total_trades,
                "win_rate": round(metrics.win_rate, 1),
                "expectancy": round(metrics.expectancy, 2),
                "profit_factor": round(metrics.profit_factor, 2),
                "max_dd_pct": round(metrics.max_drawdown_pct, 2),
                "sharpe": metrics.sharpe_approx,
            }
        )
    print(pd.DataFrame(rows).set_index("bucket").to_string())


async def main() -> None:
    args = parse_args()
    setup_logging("development")
    set_correlation_id()

    if args.start >= args.end:
        raise SystemExit(f"--start {args.start.date()} must be before --end {args.end.date()}")

    t0 = time.monotonic()

    regime_config = RegimeConfig(
        trend_window_days=args.trend_window_days,
        bull_threshold_pct=args.bull_threshold_pct,
        bear_threshold_pct=args.bear_threshold_pct,
    )

    try:
        nifty_daily = await load_index_daily_close(
            NIFTY_SYMBOL, args.start, args.end, args.interval
        )
        vix_daily = await load_index_daily_close(VIX_SYMBOL, args.start, args.end, args.interval)
        candles_by_symbol = await load_candles(args.symbols, args.start, args.end, args.interval)
    finally:
        await close_engine()

    if not candles_by_symbol:
        raise SystemExit("No candles loaded — check symbols and date range")

    calendar = build_regime_calendar(nifty_daily, vix_daily, regime_config)
    logger.info(
        "regime_calendar_built",
        days=len(calendar),
        regime_counts=calendar.value_counts().to_dict(),
        elapsed_s=round(time.monotonic() - t0, 1),
    )

    catalog = build_default_catalog()
    comparator = StrategyComparator(catalog)
    trades_by_strategy: dict[str, list[BacktestTrade]] = defaultdict(list)
    for symbol, candles in candles_by_symbol.items():
        result = comparator.compare(candles, symbol=symbol)
        for strategy_id, metrics in result.metrics_by_strategy.items():
            trades_by_strategy[strategy_id].extend(metrics.trades)

    for strategy_id, trades in trades_by_strategy.items():
        if not trades:
            continue
        print()
        print("=" * 90)
        print(f"Strategy: {strategy_id} ({len(trades)} total trades across all symbols)")
        print("=" * 90)
        regime_buckets = attribute_by_regime(trades, calendar, strategy_id)
        _print_regime_table(regime_buckets, "By market regime")
        expiry_buckets = attribute_by_expiry_week(trades, strategy_id)
        _print_regime_table(expiry_buckets, "By expiry week")

    logger.info("total_done", elapsed_s=round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
