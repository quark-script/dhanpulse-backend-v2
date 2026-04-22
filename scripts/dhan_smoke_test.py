"""Smoke test for Dhan Data API.

Verifies creds work by hitting:
  1. LTP endpoint (instant, cheap)
  2. Intraday chart (last trading day, 5-min candles)
  3. Historical chart (last 5 daily candles)

Run: uv run python scripts/dhan_smoke_test.py
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

from app.core.config import settings
from app.data_providers.dhan.client import DhanAPIError, DhanClient
from app.data_providers.dhan.security_map import get_default_security_map


async def main() -> None:
    if not settings.dhan_access_token or not settings.dhan_client_id:
        raise SystemExit(
            "DHAN_ACCESS_TOKEN or DHAN_CLIENT_ID not set in .env"
        )

    sec_map = get_default_security_map()
    reliance = sec_map.get_or_raise("RELIANCE")

    client = DhanClient(
        access_token=settings.dhan_access_token,
        client_id=settings.dhan_client_id,
    )

    try:
        print("=" * 60)
        print("TEST 1: LTP (RELIANCE + TCS)")
        print("=" * 60)
        instruments = sec_map.to_dhan_instrument_list(["RELIANCE", "TCS"])
        ltp = await client.fetch_ltp(instruments)
        print(f"Response: {ltp}")

        print()
        print("=" * 60)
        print("TEST 2: Intraday 5-min candles (RELIANCE, last 5 days)")
        print("=" * 60)
        to_date = datetime.now()
        from_date = to_date - timedelta(days=5)
        intraday = await client.fetch_intraday(
            security_id=reliance.security_id,
            exchange_segment=reliance.exchange_segment,
            instrument=reliance.instrument,
            interval=5,
            from_date=from_date,
            to_date=to_date,
        )
        print(f"Candles returned: {len(intraday.close)}")
        if intraday.close:
            print(f"First close: {intraday.close[0]}")
            print(f"Last close:  {intraday.close[-1]}")
            print(f"Volume last: {intraday.volume[-1]}")

        print()
        print("=" * 60)
        print("TEST 3: Daily historical (RELIANCE, last 10 days)")
        print("=" * 60)
        hist = await client.fetch_historical(
            security_id=reliance.security_id,
            exchange_segment=reliance.exchange_segment,
            instrument=reliance.instrument,
            from_date=to_date - timedelta(days=10),
            to_date=to_date,
        )
        print(f"Daily candles returned: {len(hist.close)}")
        for i, (t, o, h, lo, c, v) in enumerate(
            zip(
                hist.timestamp,
                hist.open,
                hist.high,
                hist.low,
                hist.close,
                hist.volume,
                strict=True,
            )
        ):
            print(
                f"  [{i}] ts={t} O={o} H={h} L={lo} C={c} V={v}"
            )

        print()
        print("ALL TESTS PASSED")

    except DhanAPIError as e:
        print(f"DHAN API ERROR: {e.status_code} {e.message}")
        print(f"Details: {e.details}")
        raise SystemExit(1) from e
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
