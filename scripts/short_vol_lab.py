"""CLI: synthetic NIFTY short-volatility screen (weekly straddle / iron fly).

Answers, from data already in the DB (NIFTY + INDIA VIX daily closes),
whether selling NIFTY weekly options has a premium that survives F&O costs
and the crash tail. See app/research/vol_premium.py for the method and its
OPTIMISTIC biases — this is a kill-screen, not a green light.

Decision rule (pre-registered):
- iv_scale=0.9 row (bias-corrected-ish) bootstrap ci_low <= 0
    -> short vol is DEAD for us. Do not buy option data, do not build it.
- ci_low > 0 AND worst drawdown survivable (< 1x margin for iron fly)
    -> obtain real expired NIFTY option prices and re-test before any money.

Run: .venv/bin/python scripts/short_vol_lab.py --start 2019-02-11
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime
from typing import TYPE_CHECKING

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.session import close_engine  # noqa: E402
from app.research.expectancy import compute_expectancy  # noqa: E402
from app.research.lab_data import (  # noqa: E402
    NIFTY_SYMBOL,
    VIX_SYMBOL,
    load_index_daily_close,
)
from app.research.vol_premium import (  # noqa: E402
    ShortVolConfig,
    simulate_short_vol,
    summarize,
)

if TYPE_CHECKING:
    import pandas as pd

GRID: list[tuple[str, ShortVolConfig]] = [
    ("straddle  iv=1.00", ShortVolConfig(iv_scale=1.0)),
    ("straddle  iv=0.90", ShortVolConfig(iv_scale=0.9)),
    ("ironfly2% iv=1.00", ShortVolConfig(iv_scale=1.0, wing_pct=2.0)),
    (
        "ironfly2% iv=0.90",
        ShortVolConfig(iv_scale=0.9, wing_pct=2.0, wing_iv_scale=1.0),
    ),
    (
        "ironfly3% iv=0.90",
        ShortVolConfig(iv_scale=0.9, wing_pct=3.0, wing_iv_scale=1.0),
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    date = lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST)  # noqa: E731
    # NIFTY weekly options launched Feb-2019; earlier data = premium, not product
    parser.add_argument("--start", type=date, default=datetime(2019, 2, 11, tzinfo=IST))
    parser.add_argument("--end", type=date, default=datetime.now(IST))
    parser.add_argument("--hold-days", type=int, default=5)
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")
    try:
        spot = await load_index_daily_close(NIFTY_SYMBOL, args.start, args.end)
        vix = await load_index_daily_close(VIX_SYMBOL, args.start, args.end)
    finally:
        await close_engine()
    if spot is None or vix is None:
        raise SystemExit("NIFTY / INDIA VIX daily candles missing — backfill first")

    print()
    print("=" * 112)
    print(
        f"SHORT-VOL SCREEN  NIFTY weekly ATM  {spot.index.min().date()} -> "
        f"{spot.index.max().date()}  hold {args.hold_days}d  (returns on margin per cycle)"
    )
    print("-" * 112)
    print(
        f"  {'config':<18} {'n':>4} {'win%':>6} {'mean%':>7} {'ci_low':>7} "
        f"{'recent%':>8} {'mean Rs':>9} {'worst Rs':>10} {'maxDD Rs':>10} {'DD/margin':>9}"
    )
    tables: dict[str, pd.DataFrame] = {}
    for label, cfg in GRID:
        cfg = ShortVolConfig(**{**cfg.__dict__, "hold_days": args.hold_days})
        t = simulate_short_vol(spot, vix, cfg)
        if t.empty:
            continue
        tables[label] = t
        stats = compute_expectancy(t)
        split = t["timestamp"].iloc[int(len(t) * 0.8)]
        recent = compute_expectancy(t[t["timestamp"] >= split])
        s = summarize(t)
        print(
            f"  {label:<18} {s.n:>4} {s.win_rate:>6.1%} {stats.mean_net_return_pct:>7.2f} "
            f"{stats.ci_low:>7.2f} {recent.mean_net_return_pct:>8.2f} {s.mean_pnl_rs:>9.0f} "
            f"{s.worst_pnl_rs:>10.0f} {s.max_drawdown_rs:>10.0f} {s.max_drawdown_x_margin:>9.2f}"
        )

    if not tables:
        raise SystemExit("No cycles simulated")
    base = next(iter(tables.values()))
    s = summarize(base)
    print("-" * 112)
    print(
        f"  Raw premium: VIX - realized vol = {s.mean_vix_minus_realized:+.2f} vol pts on average; "
        f"implied > realized in {s.pct_implied_above_realized:.0%} of weeks"
    )
    print("  Worst 5 straddle weeks (the tail that ends accounts):")
    for _, r in base.nsmallest(5, "pnl_rs").iterrows():
        print(
            f"    {r['timestamp'].date()}  NIFTY move {r['move_pct']:+6.2f}%  "
            f"VIX {r['vix']:5.1f}  P&L/lot Rs {r['pnl_rs']:>10,.0f}"
        )
    print("  Yearly P&L per lot (Rs):")
    years = sorted({y for t in tables.values() for y in summarize(t).yearly_pnl_rs})
    print("    " + f"{'config':<18}" + "".join(f"{y:>9}" for y in years))
    for label, t in tables.items():
        yp = summarize(t).yearly_pnl_rs
        print(
            "    " + f"{label:<18}" + "".join(f"{yp.get(y, 0):>9,.0f}" for y in years)
        )
    print("=" * 112)
    print(
        "Biases in the strategy's FAVOUR: VIX > ATM IV, no skew on wings, no intraday\n"
        "stops/margin calls. Treat the iv=0.90 rows as the closer-to-honest read."
    )


if __name__ == "__main__":
    asyncio.run(main())
