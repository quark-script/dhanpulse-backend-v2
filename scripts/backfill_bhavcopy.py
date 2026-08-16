"""Free daily backfill from NSE bhavcopy archives (no Dhan Data API needed).

Downloads NSE end-of-day bhavcopy for every symbol the point-in-time NIFTY 200
membership CSV ever listed — including names later delisted (RCOM, DHFL, ...),
which per-symbol APIs can no longer serve but the daily archives still contain.
Stores them as daily (interval_minutes=1440) candles, anchored the SAME way as
the existing Dhan daily rows (IST midnight of the trading date) so the two align.

Two archive formats are handled:
  - OLD (<= 2024-06): content/historical/EQUITIES/YYYY/MON/cmDDMONYYYYbhav.csv.zip
  - NEW (UDiFF):      content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip
The NSE trading calendar is taken from the NIFTY daily candles already in the DB,
so holidays are skipped (no wasted 404s). Idempotent (ON CONFLICT DO NOTHING).

Run:
  poetry run python scripts/backfill_bhavcopy.py \
    --membership-csv /home/vipulchaudhary/Downloads/nifty200_2014-01-01_to_2026-12-31.csv
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import zipfile
from datetime import date, datetime

import httpx
import pandas as pd

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import select, text  # noqa: E402

from app.core.constants import IST  # noqa: E402
from app.db.models.stock import StockModel  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.momentum_portfolio import explode_membership_snapshots  # noqa: E402

UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
ARCH = "https://nsearchives.nseindia.com"
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
NEW_FORMAT_FROM = date(2024, 7, 1)
CONCURRENCY = 8


# Close-price ratios (ex-date close / prior close) produced by common Indian
# splits & bonuses. Momentum uses per-stock RETURNS (scale-invariant), so each
# bhavcopy series just needs its own split/bonus gaps removed to be valid.
CA_RATIOS = [0.1, 0.125, 0.2, 0.25, 0.3333, 0.4, 0.5, 0.6, 0.6667, 0.75, 0.8333]


def _match_ca_ratio(r: float) -> float | None:
    """Return the clean split/bonus ratio r matches (a >15% drop), else None."""
    if r >= 0.86 or r <= 0.0:
        return None
    for cr in CA_RATIOS:
        if abs(r - cr) <= 0.025 * cr:
            return cr
    return None


def back_adjust(rows: list[dict]) -> None:
    """Back-adjust a symbol's OHLC in place for its own splits/bonuses.

    Walks newest->oldest; at each clean-ratio overnight gap, scales all EARLIER
    prices by that ratio so the artificial gap disappears and recent prices stay
    at their raw values (standard back-adjustment). Volume is left raw (unused).
    """
    rows.sort(key=lambda x: x["timestamp"])
    closes = [x["close"] for x in rows]
    n = len(closes)
    adj = [1.0] * n
    cum = 1.0
    for t in range(n - 1, 0, -1):
        if closes[t - 1]:
            m = _match_ca_ratio(closes[t] / closes[t - 1])
            if m is not None:
                cum *= m
        adj[t - 1] = cum
    for i, x in enumerate(rows):
        f = adj[i]
        if f != 1.0:
            x["open"] *= f
            x["high"] *= f
            x["low"] *= f
            x["close"] *= f


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--membership-csv", required=True)
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default="2026-12-31")
    p.add_argument(
        "--all-symbols",
        action="store_true",
        help="Fetch every member symbol (default: only those missing from DB).",
    )
    return p.parse_args()


def _urls(d: date) -> list[str]:
    """Primary + fallback bhavcopy URLs for a trading date."""
    ymd = d.strftime("%Y%m%d")
    new = f"{ARCH}/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
    old = (
        f"{ARCH}/content/historical/EQUITIES/{d.year}/{MON[d.month - 1]}/"
        f"cm{d.strftime('%d')}{MON[d.month - 1]}{d.year}bhav.csv.zip"
    )
    return [new, old] if d >= NEW_FORMAT_FROM else [old, new]


def _parse(content: bytes, targets: set[str]) -> list[tuple[str, float, float, float, float, int]]:
    """Extract (symbol, o, h, l, c, volume) EQ rows for target symbols."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(io.BytesIO(zf.read(name)))
    df.columns = [c.strip() for c in df.columns]
    if "TckrSymb" in df.columns:  # NEW UDiFF format
        df = df[df["SctySrs"] == "EQ"]
        cols = {"sym": "TckrSymb", "o": "OpnPric", "h": "HghPric",
                "l": "LwPric", "c": "ClsPric", "v": "TtlTradgVol"}
    else:  # OLD format
        df = df[df["SERIES"] == "EQ"]
        cols = {"sym": "SYMBOL", "o": "OPEN", "h": "HIGH",
                "l": "LOW", "c": "CLOSE", "v": "TOTTRDQTY"}
    df = df[df[cols["sym"]].isin(targets)]
    out = []
    for _, r in df.iterrows():
        out.append((
            str(r[cols["sym"]]), float(r[cols["o"]]), float(r[cols["h"]]),
            float(r[cols["l"]]), float(r[cols["c"]]), int(float(r[cols["v"]])),
        ))
    return out


async def _fetch_day(
    client: httpx.AsyncClient, d: date, targets: set[str], sem: asyncio.Semaphore
) -> tuple[date, list]:
    async with sem:
        for url in _urls(d):
            for _attempt in range(3):
                try:
                    resp = await client.get(url)
                except httpx.HTTPError:
                    await asyncio.sleep(1.0)
                    continue
                if resp.status_code == 200 and resp.content[:2] == b"PK":
                    try:
                        return d, _parse(resp.content, targets)
                    except (zipfile.BadZipFile, StopIteration, KeyError):
                        break
                if resp.status_code in (429, 503):
                    await asyncio.sleep(1.5)
                    continue
                break  # 404 -> try next url format
    return d, []


async def trading_days(start: date, end: date) -> list[date]:
    factory = _get_session_factory()
    async with factory() as session:
        rows = await session.execute(text(
            "SELECT DISTINCT (c.timestamp AT TIME ZONE 'Asia/Kolkata')::date AS d "
            "FROM candles c JOIN stocks s ON s.id=c.stock_id "
            "WHERE s.symbol='NIFTY' AND c.interval_minutes=1440 "
            "AND (c.timestamp AT TIME ZONE 'Asia/Kolkata')::date BETWEEN :a AND :b "
            "ORDER BY d"
        ), {"a": start, "b": end})
        return [r[0] for r in rows]


async def existing_daily_symbols() -> set[str]:
    factory = _get_session_factory()
    async with factory() as session:
        rows = await session.execute(text(
            "SELECT DISTINCT s.symbol FROM stocks s JOIN candles c ON c.stock_id=s.id "
            "WHERE c.interval_minutes=1440"
        ))
        return {r[0] for r in rows}


async def ensure_stocks(symbols: set[str]) -> dict[str, str]:
    """Create stock rows for any missing symbols; return symbol -> id map."""
    factory = _get_session_factory()
    async with factory() as session:
        existing = {
            s.symbol: str(s.id)
            for s in (await session.execute(select(StockModel))).scalars()
        }
        new = [s for s in symbols if s not in existing]
        for sym in new:
            session.add(StockModel(symbol=sym, name=sym, is_index=False, is_active=True))
        if new:
            await session.commit()
            for s in (await session.execute(select(StockModel))).scalars():
                existing[s.symbol] = str(s.id)
    return existing


async def main() -> None:
    args = parse_args()
    start = datetime.fromisoformat(args.start).date()
    end = datetime.fromisoformat(args.end).date()

    tidy = explode_membership_snapshots(pd.read_csv(args.membership_csv))
    targets = set(tidy["symbol"].unique())
    if not args.all_symbols:
        targets -= await existing_daily_symbols()
    print(f"Target symbols to backfill: {len(targets)}")

    days = await trading_days(start, end)
    print(f"Trading days {start}..{end}: {len(days)}")

    sem = asyncio.Semaphore(CONCURRENCY)
    collected: dict[str, list[dict]] = {}
    done = 0
    async with httpx.AsyncClient(
        timeout=30.0, headers={"User-Agent": UA, "Accept": "*/*"}, follow_redirects=True
    ) as client:
        tasks = [_fetch_day(client, d, targets, sem) for d in days]
        for coro in asyncio.as_completed(tasks):
            d, rows = await coro
            ts = datetime(d.year, d.month, d.day, tzinfo=IST)
            for sym, o, h, low, c, v in rows:
                collected.setdefault(sym, []).append({
                    "timestamp": ts, "open": o, "high": h, "low": low,
                    "close": c, "volume": v, "provider": "NSE_BHAVCOPY",
                    "interval_minutes": 1440,
                })
            done += 1
            if done % 250 == 0:
                print(f"  fetched {done}/{len(days)} days, "
                      f"{sum(len(v) for v in collected.values())} rows so far")

    print(f"Collected {sum(len(v) for v in collected.values())} rows for "
          f"{len(collected)} symbols. Writing ...")
    id_map = await ensure_stocks(set(collected))
    factory = _get_session_factory()
    total = 0
    async with factory() as session:
        repo = CandleRepository(session)
        for sym, rows in collected.items():
            back_adjust(rows)  # fix each series' own split/bonus gaps
            for r in rows:
                r["stock_id"] = id_map[sym]
            total += await repo.bulk_upsert(rows)
        await session.commit()
    await close_engine()
    print(f"Done. Upserted {total} daily candles across {len(collected)} symbols.")


if __name__ == "__main__":
    asyncio.run(main())
