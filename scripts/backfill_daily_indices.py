"""CLI: backfill DAILY index candles (interval_minutes=1440) from Dhan.

Dhan's intraday API only reaches ~mid-2017 for equities and ~Aug-2021 for
INDIA VIX, but its daily endpoint serves index history back to ~2014. The
regime calendar (#31) needs only daily closes, so daily VIX + NIFTY fill
the pre-2021 regime gap for the Edge Discovery Lab (refs #48).

Idempotent: upserts with ON CONFLICT DO NOTHING. Daily candles land at a
different timestamp than any 5-min bar, so they coexist in the candles
table distinguished by interval_minutes=1440.

Example:
  poetry run python scripts/backfill_daily_indices.py \
    --symbols NIFTY,"INDIA VIX" --start 2017-01-01
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta

import structlog

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.data_providers.dhan.client import DhanClient  # noqa: E402
from app.data_providers.dhan.provider import DhanDataProvider  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.utils.candle_validator import validate_candles  # noqa: E402

logger = structlog.get_logger(__name__)

# Dhan's daily endpoint accepts long windows; chunk by ~4 years to be safe.
CHUNK_DAYS = 365 * 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=["NIFTY", "INDIA VIX"],
        help="Comma-separated index symbols (default: NIFTY, INDIA VIX)",
    )
    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime(2017, 1, 1, tzinfo=IST),
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.now(IST),
    )
    return parser.parse_args()


async def backfill_symbol_daily(
    provider: DhanDataProvider,
    symbol: str,
    start: datetime,
    end: datetime,
) -> tuple[int, int, list[str]]:
    """Fetch + store daily candles for one symbol. Returns (fetched, stored, errors)."""
    factory = _get_session_factory()
    fetched = 0
    stored = 0
    all_errors: list[str] = []

    async with factory() as session:
        stock = await StockRepository(session).find_by_symbol(symbol)
        if stock is None:
            return 0, 0, [f"Stock not in DB: {symbol}"]
        candle_repo = CandleRepository(session)

        current = start
        while current < end:
            chunk_end = min(current + timedelta(days=CHUNK_DAYS), end)
            try:
                resp = await provider.fetch_daily_range(
                    symbol, from_date=current, to_date=chunk_end
                )
            except Exception as exc:
                # Pre-listing windows 400 for recent IPOs — skip the chunk,
                # keep the ones after the listing date.
                all_errors.append(f"{current.date()}..{chunk_end.date()}: {exc}")
                current = chunk_end + timedelta(days=1)
                await asyncio.sleep(0.3)
                continue
            valid, errors = validate_candles(resp.candles)
            fetched += len(resp.candles)
            all_errors.extend(errors[:3])
            if valid:
                stored += await candle_repo.bulk_upsert(
                    [
                        {
                            "stock_id": stock.id,
                            "timestamp": c.timestamp,
                            "open": c.open,
                            "high": c.high,
                            "low": c.low,
                            "close": c.close,
                            "volume": c.volume,
                            "provider": "DHAN",
                            "interval_minutes": 1440,
                        }
                        for c in valid
                    ]
                )
            current = chunk_end + timedelta(days=1)
            await asyncio.sleep(0.3)  # stay under Dhan's rate limit

        await session.commit()
    return fetched, stored, all_errors


async def main() -> None:
    args = parse_args()
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.dhan_access_token or not settings.dhan_client_id:
        raise SystemExit("DHAN_ACCESS_TOKEN or DHAN_CLIENT_ID not set in .env")

    client = DhanClient(
        access_token=settings.dhan_access_token,
        client_id=settings.dhan_client_id,
    )
    provider = DhanDataProvider(client=client)

    try:
        for symbol in args.symbols:
            fetched, stored, errors = await backfill_symbol_daily(
                provider, symbol, args.start, args.end
            )
            print(
                f"  {symbol}: fetched={fetched} stored={stored} "
                f"errors={len(errors)}"
            )
            for e in errors[:5]:
                print(f"    {e}")
    finally:
        await client.close()
        await close_engine()


if __name__ == "__main__":
    asyncio.run(main())
