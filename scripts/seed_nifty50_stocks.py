"""CLI: seed the stocks table with NIFTY 50 constituents + indices.

Idempotent; safe to re-run.

Run: uv run python scripts/seed_nifty50_stocks.py
"""

from __future__ import annotations

import asyncio

from app.core.config import settings
from app.core.logging import set_correlation_id, setup_logging
from app.db.seeds.nifty50 import seed_nifty50
from app.db.session import _get_session_factory, close_engine


async def main() -> None:
    setup_logging(settings.environment)
    set_correlation_id()

    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")

    factory = _get_session_factory()
    try:
        async with factory() as session:
            result = await seed_nifty50(session)
            await session.commit()
        print(
            f"Seeded {result.stocks_upserted} stocks + "
            f"{result.indices_upserted} indices "
            f"({result.total} total)"
        )
    finally:
        await close_engine()


if __name__ == "__main__":
    asyncio.run(main())
