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
        zip(
            constituents["Symbol"].astype(str),
            constituents["Company Name"],
            strict=True,
        )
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
