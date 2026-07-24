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
from sqlalchemy import select  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.data_providers.dhan.client import DhanClient  # noqa: E402
from app.data_providers.dhan.provider import DhanDataProvider  # noqa: E402
from app.data_providers.dhan.security_map import (  # noqa: E402
    SecurityInfo,
    get_default_security_map,
)
from app.db.models.stock import StockModel  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402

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
            select(StockModel.symbol, StockModel.dhan_security_id)
            .where(
                StockModel.is_index.is_(False),
                StockModel.is_active.is_(True),
                StockModel.dhan_security_id.is_not(None),
            )
            .order_by(StockModel.symbol)
        )
        rows = result.all()

    # The default map only knows NIFTY-50; register the rest from the DB.
    security_map = get_default_security_map()
    symbols: list[str] = []
    for symbol, sec_id in rows:
        symbols.append(symbol)
        if security_map.get(symbol) is None:
            security_map.add(
                symbol,
                SecurityInfo(
                    security_id=sec_id,
                    symbol=symbol,
                    exchange_segment="NSE_EQ",
                    instrument="EQUITY",
                ),
            )

    print(f"Backfilling daily candles for {len(symbols)} equities...")
    client = DhanClient(
        access_token=settings.dhan_access_token,
        client_id=settings.dhan_client_id,
    )
    provider = DhanDataProvider(client=client, security_map=security_map)
    total_stored = 0
    failures: list[str] = []
    try:
        for i, symbol in enumerate(symbols, 1):
            try:
                fetched, stored, errors = await backfill_symbol_daily(
                    provider, symbol, args.start, args.end
                )
            except Exception as exc:
                failures.append(f"{symbol}: {exc}")
                continue
            total_stored += stored
            print(
                f"  [{i}/{len(symbols)}] {symbol}: fetched={fetched} "
                f"stored={stored} errors={len(errors)}",
                flush=True,
            )
    finally:
        await client.close()
        await close_engine()
    print(f"Done. stored={total_stored}, failures={len(failures)}")
    for f in failures:
        print(f"  FAILED {f}")


if __name__ == "__main__":
    asyncio.run(main())
