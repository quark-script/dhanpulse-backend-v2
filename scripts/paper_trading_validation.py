"""CLI: 3-month paper-trading validation via historical replay (closes #36).

Replays backfilled candles through the live ExecutionLoop and validates the
result against the backtest engine over the same data, bucketed by market
condition (volatile / low-volume / expiry-week / normal). Prints a pass/fail
report against the issue's three exit criteria.

Example:
  uv run python scripts/paper_trading_validation.py \
    --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK \
    --start 2026-01-20 --end 2026-04-20 --strategy orb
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
logging.getLogger("app.engine").setLevel(logging.WARNING)
logging.getLogger("app.services.risk").setLevel(logging.WARNING)

from app.backtesting.comparison import build_default_catalog  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.engine.live.validation import (  # noqa: E402
    PaperTradingValidator,
    ValidationConfig,
)

if TYPE_CHECKING:
    from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_end = datetime.now(IST).date()
    default_start = default_end - timedelta(days=90)  # ~3 months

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
        help="Start date YYYY-MM-DD (default: 90 days ago)",
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_end, datetime.min.time(), tzinfo=IST),
        help="End date YYYY-MM-DD (default: today)",
    )
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--strategy", type=str, default="orb", help="Strategy id")
    parser.add_argument(
        "--tolerance-pct",
        type=float,
        default=25.0,
        help="Allowed band around backtest PnL (default 25%%)",
    )
    return parser.parse_args()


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
            candles = await candle_repo.find_by_range(
                stock_id=str(stock.id),
                start=start,
                end=end,
                interval_minutes=interval,
            )
            if not candles:
                logger.warning("no_candles", symbol=symbol)
                continue
            out[symbol] = pd.DataFrame(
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
            logger.info("loaded", symbol=symbol, rows=len(out[symbol]))
    return out


def make_strategy_factory(strategy_id: str):
    def factory() -> BaseStrategy:
        return build_default_catalog().get(strategy_id)

    return factory


def print_report(report, window: str) -> None:
    c = report.comparison
    print()
    print("=" * 78)
    print(f"PAPER-TRADING VALIDATION (#36) — replay {window}")
    print("=" * 78)
    print(
        f"  live:     {c.live.trades:>4} trades  "
        f"pnl={c.live.total_pnl:>12,.0f}  win={c.live.win_rate:.1%}"
    )
    print(
        f"  backtest: {c.backtest.trades:>4} trades  "
        f"pnl={c.backtest.total_pnl:>12,.0f}  win={c.backtest.win_rate:.1%}"
    )
    print(
        f"  delta:    pnl={c.pnl_delta:>+12,.0f}  "
        f"trades={c.trade_count_delta:>+4}  win={c.win_rate_delta:>+.1%}"
    )
    print(f"  decisions logged: {report.total_decisions}  "
          f"operational failures: {report.operational_failures}")
    print("-" * 78)
    print("  Condition buckets:")
    for b in sorted(report.buckets, key=lambda x: x.condition):
        print(
            f"    {b.condition:<11} days={b.days:>3}  trades={b.trades:>4}  "
            f"pnl={b.pnl:>12,.0f}  failures={b.failures}"
        )
    print("-" * 78)
    print("  Exit criteria:")
    for cr in report.criteria:
        mark = "PASS" if cr.passed else "FAIL"
        print(f"    [{mark}] {cr.name:<28} {cr.detail}")
    print("=" * 78)
    print(f"  RESULT: {'PASS' if report.passed else 'FAIL'}")
    print("=" * 78)


async def main() -> None:
    setup_logging()
    set_correlation_id()
    args = parse_args()

    candles = await load_candles(args.symbols, args.start, args.end, args.interval)
    if not candles:
        print("No candles loaded — nothing to validate.")
        await close_engine()
        return

    validator = PaperTradingValidator(
        strategy_factory=make_strategy_factory(args.strategy),
        config=ValidationConfig(pnl_tolerance_pct=args.tolerance_pct),
    )
    report = await validator.validate(candles)
    window = f"{args.start.date()} → {args.end.date()}  [{args.strategy}]"
    print_report(report, window)

    await close_engine()


if __name__ == "__main__":
    asyncio.run(main())
