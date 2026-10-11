"""Free weekly price refresh — pull recent NSE bhavcopy up to today.

The full backfill takes trading days from the NIFTY candles already in the DB,
so it can't fetch days *after* the last stored date. This script fills that gap:
it walks weekdays from the last stored daily candle to today, downloads each
day's bhavcopy (holidays 404 and are skipped), and upserts closes for every
symbol we already track. Free — no Dhan Data API.

The equity bhavcopy carries no index rows, so NIFTY / INDIA VIX daily closes
(the regime inputs for the weekly screen) come from NSE's separate
all-indices closing file, walked from their own last stored date.

Run weekly before the screen:
  poetry run python scripts/weekly_refresh.py
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
from datetime import date, datetime, timedelta

import httpx

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import text  # noqa: E402

from app.core.constants import IST  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from scripts.backfill_bhavcopy import (  # noqa: E402
    ARCH,
    CONCURRENCY,
    UA,
    _fetch_day,
    existing_daily_symbols,
)

# NSE index name -> symbol in our stocks table.
INDEX_SYMBOLS = {"Nifty 50": "NIFTY", "India VIX": "INDIA VIX"}


def weekdays_after(last: date, today: date) -> list[date]:
    """Mon-Fri dates after `last` up to `today`; holidays just 404 and skip."""
    days = []
    d = last + timedelta(days=1)
    while d <= today:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def parse_index_closes(
    content: bytes,
) -> dict[str, tuple[float, float, float, float, int]]:
    """(o, h, l, c, volume) per tracked index from ind_close_all_DDMMYYYY.csv."""
    out: dict[str, tuple[float, float, float, float, int]] = {}
    for row in csv.DictReader(io.StringIO(content.decode("utf-8-sig"))):
        sym = INDEX_SYMBOLS.get((row.get("Index Name") or "").strip())
        if sym is None:
            continue
        vol = (row.get("Volume") or "").strip()
        out[sym] = (
            float(row["Open Index Value"]), float(row["High Index Value"]),
            float(row["Low Index Value"]), float(row["Closing Index Value"]),
            int(float(vol)) if vol not in ("", "-") else 0,  # VIX has none
        )
    return out


async def _fetch_index_day(
    client: httpx.AsyncClient, d: date, sem: asyncio.Semaphore
) -> tuple[date, dict[str, tuple[float, float, float, float, int]]]:
    url = f"{ARCH}/content/indices/ind_close_all_{d.strftime('%d%m%Y')}.csv"
    async with sem:
        for _attempt in range(3):
            try:
                resp = await client.get(url)
            except httpx.HTTPError:
                await asyncio.sleep(1.0)
                continue
            if resp.status_code == 200:
                try:
                    return d, parse_index_closes(resp.content)
                except (KeyError, ValueError, UnicodeDecodeError):
                    break
            if resp.status_code in (429, 503):
                await asyncio.sleep(1.5)
                continue
            break  # 404 -> holiday
    return d, {}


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


async def _index_last_days() -> dict[str, tuple[str, date]]:
    """symbol -> (stock id, last stored daily date) for the tracked indices."""
    factory = _get_session_factory()
    async with factory() as session:
        rows = await session.execute(text(
            "SELECT s.symbol, s.id, "
            "max((c.timestamp AT TIME ZONE 'Asia/Kolkata')::date) "
            "FROM stocks s JOIN candles c ON c.stock_id = s.id "
            "WHERE c.interval_minutes=1440 AND s.symbol = ANY(:syms) "
            "GROUP BY s.symbol, s.id"
        ), {"syms": list(INDEX_SYMBOLS.values())})
        return {r[0]: (str(r[1]), r[2]) for r in rows}


async def _refresh_equities(today: date) -> None:
    last, id_map = await _last_and_symbols()
    targets = set(id_map) & await existing_daily_symbols()
    days = weekdays_after(last, today)

    if not days:
        print(f"Already current through {last}. Nothing to refresh.")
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
    print(f"Done. Upserted {total} new daily candles across "
          f"{len(collected)} symbols (now current through ~{today}).")


async def _refresh_indices(today: date) -> None:
    tracked = await _index_last_days()
    if not tracked:
        print("No index daily candles in the DB — run the index backfill first.")
        return
    last = min(d for _, d in tracked.values())
    days = weekdays_after(last, today)
    if not days:
        print(f"Indices already current through {last}.")
        return
    print(f"Refreshing {len(days)} weekday(s) {days[0]}..{days[-1]} "
          f"for indices {sorted(tracked)} ...")

    sem = asyncio.Semaphore(CONCURRENCY)
    candles: list[dict] = []
    async with httpx.AsyncClient(
        timeout=30.0, headers={"User-Agent": UA, "Accept": "*/*"},
        follow_redirects=True,
    ) as client:
        for coro in asyncio.as_completed(
            [_fetch_index_day(client, dd, sem) for dd in days]
        ):
            dd, rows = await coro
            ts = datetime(dd.year, dd.month, dd.day, tzinfo=IST)
            for sym, (o, h, low, c, v) in rows.items():
                if sym not in tracked:
                    continue
                candles.append({
                    "stock_id": tracked[sym][0], "timestamp": ts, "open": o,
                    "high": h, "low": low, "close": c, "volume": v,
                    "provider": "NSE_INDEX", "interval_minutes": 1440,
                })

    factory = _get_session_factory()
    async with factory() as session:
        total = await CandleRepository(session).bulk_upsert(candles)
        await session.commit()
    print(f"Done. Upserted {total} new daily index candles.")


async def main() -> None:
    today = datetime.now(IST).date()
    try:
        await _refresh_equities(today)
        await _refresh_indices(today)
    finally:
        await close_engine()


if __name__ == "__main__":
    asyncio.run(main())
