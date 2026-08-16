"""Free weekly price refresh — pull recent NSE bhavcopy up to today.

The full backfill takes trading days from the NIFTY candles already in the DB,
so it can't fetch days *after* the last stored date. This script fills that gap:
it walks weekdays from the last stored daily candle to today, downloads each
day's bhavcopy (holidays 404 and are skipped), and upserts closes for every
symbol we already track. Free — no Dhan Data API.

Run weekly before the screen:
  poetry run python scripts/weekly_refresh.py
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta

import httpx

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import text  # noqa: E402

from app.core.constants import IST  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from scripts.backfill_bhavcopy import (  # noqa: E402
    CONCURRENCY,
    UA,
    _fetch_day,
    existing_daily_symbols,
)


async def _last_and_symbols() -> tuple[date, dict[str, str]]:
    factory = _get_session_factory()
    async with factory() as session:
        last = (await session.execute(text(
            "SELECT max((timestamp AT TIME ZONE 'Asia/Kolkata')::date) "
            "FROM candles WHERE interval_minutes=1440"
        ))).scalar()
        rows = await session.execute(text(
            "SELECT s.symbol, s.id FROM stocks s "
            "WHERE s.id IN (SELECT DISTINCT stock_id FROM candles "
            "WHERE interval_minutes=1440)"
        ))
        id_map = {r[0]: str(r[1]) for r in rows}
    return last, id_map


async def main() -> None:
    last, id_map = await _last_and_symbols()
    targets = set(id_map) & await existing_daily_symbols()
    today = datetime.now(IST).date()
    days = []
    d = last + timedelta(days=1)
    while d <= today:
        if d.weekday() < 5:  # Mon-Fri; holidays just 404 and skip
            days.append(d)
        d += timedelta(days=1)

    if not days:
        print(f"Already current through {last}. Nothing to refresh.")
        await close_engine()
        return
    print(f"Refreshing {len(days)} weekday(s) {days[0]}..{days[-1]} "
          f"for {len(targets)} symbols ...")

    sem = asyncio.Semaphore(CONCURRENCY)
    collected: dict[str, list[dict]] = {}
    async with httpx.AsyncClient(
        timeout=30.0, headers={"User-Agent": UA, "Accept": "*/*"},
        follow_redirects=True,
    ) as client:
        for coro in asyncio.as_completed(
            [_fetch_day(client, dd, targets, sem) for dd in days]
        ):
            dd, rows = await coro
            ts = datetime(dd.year, dd.month, dd.day, tzinfo=IST)
            for sym, o, h, low, c, v in rows:
                collected.setdefault(sym, []).append({
                    "stock_id": id_map[sym], "timestamp": ts, "open": o,
                    "high": h, "low": low, "close": c, "volume": v,
                    "provider": "NSE_BHAVCOPY", "interval_minutes": 1440,
                })

    factory = _get_session_factory()
    total = 0
    async with factory() as session:
        repo = CandleRepository(session)
        for rows in collected.values():
            total += await repo.bulk_upsert(rows)
        await session.commit()
    await close_engine()
    print(f"Done. Upserted {total} new daily candles across "
          f"{len(collected)} symbols (now current through ~{today}).")


if __name__ == "__main__":
    asyncio.run(main())
