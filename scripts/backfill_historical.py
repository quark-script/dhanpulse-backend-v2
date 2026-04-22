"""CLI: backfill historical OHLCV candles for NIFTY 50 + indices from Dhan.

Per-symbol transactions with idempotent upsert (ON CONFLICT DO NOTHING),
so re-runs safely catch up from any partial state.

Examples:
  # Full 2-year NIFTY 50 + indices at 5-min
  uv run python scripts/backfill_historical.py \
    --start 2024-04-21 --end 2026-04-21 --include-indices

  # Dry-run smoke for 1 symbol, last 7 days
  uv run python scripts/backfill_historical.py \
    --symbols RELIANCE --start 2026-04-14 --end 2026-04-21 --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from datetime import datetime, timedelta

import structlog

# Silence SQLAlchemy echo before any app.* import triggers engine init.
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from app.core.config import settings  # noqa: E402
from app.core.constants import IST, VALID_INTERVALS  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.data_providers.dhan.client import DhanClient  # noqa: E402
from app.data_providers.dhan.provider import DhanDataProvider  # noqa: E402
from app.data_providers.dhan.security_map import (  # noqa: E402
    NIFTY_50_STOCKS,
    get_default_security_map,
)
from app.db.seeds.nifty50 import seed_nifty50  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.services.backfill import BackfillProgress, BackfillService  # noqa: E402

logger = structlog.get_logger(__name__)

INDEX_SYMBOLS = ["NIFTY", "BANKNIFTY", "INDIA VIX"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_end = datetime.now(IST).date()
    default_start = default_end - timedelta(days=365 * 2)

    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_start, datetime.min.time(), tzinfo=IST),
        help="Start date YYYY-MM-DD (default: 2 years ago)",
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_end, datetime.min.time(), tzinfo=IST),
        help="End date YYYY-MM-DD (default: today)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=5,
        choices=VALID_INTERVALS,
        help="Candle interval in minutes (default: 5)",
    )
    parser.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=None,
        help="Comma-separated symbols (default: all NIFTY 50)",
    )
    parser.add_argument(
        "--include-indices",
        action="store_true",
        help="Also backfill NIFTY / BANKNIFTY / INDIA VIX",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch from Dhan but skip DB writes",
    )
    parser.add_argument(
        "--skip-seed",
        action="store_true",
        help="Don't run the NIFTY 50 stocks seed before backfill",
    )
    return parser.parse_args()


def validate_config() -> None:
    if not settings.dhan_access_token or not settings.dhan_client_id:
        raise SystemExit("DHAN_ACCESS_TOKEN or DHAN_CLIENT_ID not set in .env")
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")


def resolve_symbols(args: argparse.Namespace) -> list[str]:
    sec_map = get_default_security_map()
    if args.symbols:
        unknown = [s for s in args.symbols if sec_map.get(s) is None]
        if unknown:
            raise SystemExit(f"Unknown symbols: {unknown}")
        return list(args.symbols)

    symbols = list(NIFTY_50_STOCKS.keys())
    if args.include_indices:
        symbols.extend(INDEX_SYMBOLS)
    return symbols


async def run_seed() -> None:
    factory = _get_session_factory()
    async with factory() as session:
        result = await seed_nifty50(session)
        await session.commit()
    logger.info(
        "seed_complete",
        stocks=result.stocks_upserted,
        indices=result.indices_upserted,
    )


async def backfill_one(
    provider: DhanDataProvider,
    symbol: str,
    start: datetime,
    end: datetime,
    interval: int,
    dry_run: bool,
) -> BackfillProgress:
    factory = _get_session_factory()
    async with factory() as session:
        svc = BackfillService(provider, session)
        progress = await svc.backfill_symbol(
            symbol=symbol, from_date=start, to_date=end, interval=interval
        )
        if dry_run:
            await session.rollback()
        else:
            await session.commit()
    return progress


async def main() -> None:
    args = parse_args()
    setup_logging(settings.environment)
    set_correlation_id()
    validate_config()

    if args.start >= args.end:
        raise SystemExit(f"--start {args.start.date()} must be before --end {args.end.date()}")

    symbols = resolve_symbols(args)

    logger.info(
        "backfill_starting",
        symbols=len(symbols),
        start=args.start.date().isoformat(),
        end=args.end.date().isoformat(),
        interval=args.interval,
        dry_run=args.dry_run,
    )

    if not args.skip_seed and not args.dry_run:
        await run_seed()

    client = DhanClient(
        access_token=settings.dhan_access_token,
        client_id=settings.dhan_client_id,
    )
    provider = DhanDataProvider(client=client)

    t0 = time.monotonic()
    per_symbol: dict[str, BackfillProgress] = {}
    total_fetched = 0
    total_stored = 0
    symbols_completed = 0

    try:
        for i, symbol in enumerate(symbols, start=1):
            try:
                progress = await backfill_one(
                    provider=provider,
                    symbol=symbol,
                    start=args.start,
                    end=args.end,
                    interval=args.interval,
                    dry_run=args.dry_run,
                )
            except Exception as exc:
                logger.exception("symbol_failed", symbol=symbol)
                progress = BackfillProgress(symbol=symbol)
                progress.errors.append(f"unhandled: {exc}")

            per_symbol[symbol] = progress
            total_fetched += progress.candles_fetched
            total_stored += progress.candles_stored
            if progress.is_complete and not progress.errors:
                symbols_completed += 1

            logger.info(
                "symbol_done",
                idx=i,
                total=len(symbols),
                symbol=symbol,
                fetched=progress.candles_fetched,
                stored=progress.candles_stored,
                errors=len(progress.errors),
            )
    finally:
        await client.close()
        await close_engine()

    elapsed = time.monotonic() - t0
    errors = {s: p.errors for s, p in per_symbol.items() if p.errors}

    print()
    print("=" * 60)
    print(f"Backfill done in {elapsed:.1f}s")
    print(f"  symbols:  {symbols_completed}/{len(symbols)} fully clean")
    print(f"  fetched:  {total_fetched:,} candles")
    print(f"  stored:   {total_stored:,} candles ({'DRY RUN' if args.dry_run else 'committed'})")
    print(f"  failures: {len(errors)} symbols with errors")
    if errors:
        print()
        print("Per-symbol errors (first 3 each):")
        for symbol, errs in list(errors.items())[:10]:
            for e in errs[:3]:
                print(f"  {symbol}: {e}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
