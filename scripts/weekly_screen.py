"""Weekly swing screen — stage 1 (the quant funnel) of the news+formula system.

From the CURRENT NIFTY 200, keep only genuine uptrends (close > 200-DMA and
50-DMA), rank by momentum (the validated edge: blend of 3- and 6-month return),
and flag overbought names. Also reports the current market regime so the news
stage knows how aggressive to be. Output is a shortlist to run news/catalyst
analysis on — NOT trade advice by itself.

Run:
  poetry run python scripts/weekly_screen.py \
    --membership-csv /home/vipulchaudhary/Downloads/nifty200_2014-01-01_to_2026-12-31.csv
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime

import numpy as np
import pandas as pd

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from app.research.lab_data import DAILY_INTERVAL, load_regime_calendar  # noqa: E402
from scripts.momentum_validation import load_price_matrix  # noqa: E402


def _rsi(close: pd.Series, n: int = 14) -> float:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return float(100 - 100 / (1 + rs.iloc[-1])) if not np.isnan(rs.iloc[-1]) else 50.0


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--membership-csv", required=True)
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    prices, _ = await load_price_matrix(
        datetime(2014, 1, 1), datetime(2026, 12, 31)
    )
    regime = await load_regime_calendar(
        datetime(2023, 1, 1), datetime(2026, 12, 31), DAILY_INTERVAL
    )

    # Current index members only (latest CSV snapshot), that we have prices for.
    snap = pd.read_csv(args.membership_csv).iloc[-1]
    members = {s.replace(" ", "") for s in snap["symbols"].split(",")}
    cols = [c for c in prices.columns if c in members]

    rows = []
    for sym in cols:
        s = prices[sym].dropna()
        if len(s) < 260:
            continue
        last = s.iloc[-1]
        dma200, dma50 = s.tail(200).mean(), s.tail(50).mean()
        if not (last > dma200 and last > dma50):  # uptrend filter
            continue
        ret3m = s.iloc[-1] / s.iloc[-63] - 1
        ret6m = s.iloc[-1] / s.iloc[-126] - 1
        hi52 = s.tail(252).max()
        rows.append({
            "symbol": sym, "close": round(last, 1),
            "mom": round((ret3m + ret6m) / 2 * 100, 1),
            "ret3m%": round(ret3m * 100, 1), "ret6m%": round(ret6m * 100, 1),
            "from_52wH%": round((last / hi52 - 1) * 100, 1),
            "rsi14": round(_rsi(s), 0),
        })

    df = pd.DataFrame(rows).sort_values("mom", ascending=False).head(args.top)
    cur_regime = pd.Series(regime).iloc[-1] if regime is not None else "unknown"
    as_of = prices.index.max().date()

    print(f"\nData as of {as_of} | current market regime: {cur_regime}")
    print(f"Uptrend momentum leaders in the NIFTY 200 (top {args.top}):\n")
    print(df.to_string(index=False))
    print("\nNote: RSI>75 = extended (careful chasing); from_52wH near 0 = at highs.")


if __name__ == "__main__":
    asyncio.run(main())
