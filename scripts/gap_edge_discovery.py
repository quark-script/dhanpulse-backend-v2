"""CLI: overnight-gap intraday screen — gap_fade vs gap_follow (FINDINGS pivot #2).

Loads daily OHLC for every active equity (Dhan + bhavcopy rows), builds
open/close panels, and measures open->close intraday returns after overnight
gaps, net of the intraday cost model + slippage. See app/research/gap_lab.py
for the method and its OPTIMISTIC biases — this is a kill-screen.

Decision rule (pre-registered, read BEFORE running):
- A slice PASSES only if: ROBUST in the edge report (bootstrap ci_low > 0 on
  net returns AND recent-window mean > 0, n >= 200) AND positive in >= 70% of
  calendar years. Run on the point-in-time universe (--membership-csv).
- Many slices are tested; at 95% CIs ~1 in 20 dead slices can pass by luck.
  A lone passing slice with no economic story is treated as noise.
- No pass -> overnight-gap intraday is dead too; stop pursuing intraday
  equities on daily-bar information.
- Pass -> confirm on 5-min bars with a 15:15 square-off before any capital.

Run:
  .venv/bin/python scripts/gap_edge_discovery.py \
      --membership-csv /path/nifty200_2014-01-01_to_2026-12-31.csv
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import select  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.models.stock import StockModel  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.edge_report import (  # noqa: E402
    EdgeFlag,
    EdgeReportConfig,
    build_edge_report,
)
from app.research.gap_lab import (  # noqa: E402
    GapConfig,
    gap_trades,
    return_decomposition,
    year_consistency,
)
from app.research.lab_data import (  # noqa: E402
    DAILY_INTERVAL,
    NIFTY_SYMBOL,
    load_regime_calendar,
    load_symbol_candles,
)
from app.research.momentum_portfolio import (  # noqa: E402
    build_membership_mask,
    explode_membership_snapshots,
)

DIMENSIONS: list[str | list[str]] = [
    "strategy_id",
    ["strategy_id", "gap_bucket"],
    ["strategy_id", "gap_dir"],
    ["strategy_id", "gap_type"],
    ["strategy_id", "regime"],
    ["strategy_id", "gap_type", "gap_bucket"],
    ["strategy_id", "gap_type", "gap_dir"],
]
MIN_TRADES = 200
MIN_YEAR_CONSISTENCY = 0.70


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    date = lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST)  # noqa: E731
    p.add_argument("--start", type=date, default=datetime(2014, 1, 1, tzinfo=IST))
    p.add_argument("--end", type=date, default=datetime.now(IST))
    p.add_argument(
        "--membership-csv",
        default=None,
        help="Point-in-time NIFTY 200 snapshots; omit = survivorship-BIASED run",
    )
    p.add_argument("--min-gap", type=float, default=0.5)
    p.add_argument("--slippage", type=float, default=0.02, help="% per side")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--dump", default=None, help="Write trade table to parquet")
    return p.parse_args()


def _ist_dates(ts: pd.Series) -> pd.DatetimeIndex:
    idx = pd.to_datetime(ts)
    if idx.dt.tz is not None:
        idx = idx.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return pd.DatetimeIndex(idx.dt.normalize())


async def load_ohlc_panels(
    start: datetime, end: datetime
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """(opens, closes) date x symbol panels for equities, plus NIFTY open/close."""
    factory = _get_session_factory()
    opens: dict[str, pd.Series] = {}
    closes: dict[str, pd.Series] = {}
    nifty: tuple[pd.Series, pd.Series] | None = None
    async with factory() as session:
        result = await session.execute(
            select(StockModel)
            .where(StockModel.is_active.is_(True))
            .order_by(StockModel.symbol)
        )
        candle_repo = CandleRepository(session)
        for stock in result.scalars():
            if stock.is_index and stock.symbol != NIFTY_SYMBOL:
                continue
            df = await load_symbol_candles(
                candle_repo, str(stock.id), start, end, DAILY_INTERVAL
            )
            if df.empty:
                continue
            days = _ist_dates(df["timestamp"])
            o = (
                pd.Series(df["open"].to_numpy(float), index=days)
                .groupby(level=0)
                .first()
            )
            c = (
                pd.Series(df["close"].to_numpy(float), index=days)
                .groupby(level=0)
                .last()
            )
            if stock.symbol == NIFTY_SYMBOL:
                nifty = (o, c)
            else:
                opens[stock.symbol], closes[stock.symbol] = o, c
    if nifty is None:
        raise SystemExit("NIFTY daily candles missing")
    o_panel = pd.DataFrame(opens).sort_index()
    c_panel = pd.DataFrame(closes).reindex(o_panel.index)
    # trading calendar = NIFTY's; drops stray non-trading rows
    cal = o_panel.index.intersection(nifty[1].index)
    return o_panel.loc[cal], c_panel.loc[cal], nifty[0], nifty[1]


async def main() -> None:
    args = parse_args()
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")
    try:
        opens, closes, n_open, n_close = await load_ohlc_panels(args.start, args.end)
        calendar = await load_regime_calendar(args.start, args.end, DAILY_INTERVAL)
    finally:
        await close_engine()
    print(
        f"Panels: {opens.shape[1]} symbols x {len(opens)} days "
        f"({opens.index.min().date()} -> {opens.index.max().date()})"
    )

    mask = None
    if args.membership_csv:
        tidy = explode_membership_snapshots(pd.read_csv(args.membership_csv))
        mask = build_membership_mask(tidy, opens.index, symbols=list(opens.columns))
        print(
            f"Point-in-time membership applied ({tidy['symbol'].nunique()} names ever)."
        )
    else:
        print("WARNING: no --membership-csv -> survivorship-BIASED universe.")

    regimes = {d: str(r) for d, r in calendar.items()} if calendar is not None else None
    cfg = GapConfig(min_gap_pct=args.min_gap, slippage_pct_per_side=args.slippage)
    table = gap_trades(
        opens,
        closes,
        n_open,
        n_close,
        membership=mask,
        regime_by_date=regimes,
        config=cfg,
    )
    if table.empty:
        raise SystemExit("No gap events — check data")
    if args.dump:
        table.to_parquet(args.dump, index=False)
        print(f"Dumped {len(table)} rows -> {args.dump}")

    print("\nWhere does the money accrue? Equal-weight universe, sum of daily log %:")
    print(return_decomposition(opens, closes, membership=mask).to_string())

    ts = pd.to_datetime(table["timestamp"])
    split = ts.min() + (ts.max() - ts.min()) * 0.8
    report = build_edge_report(
        table,
        recent_split_date=split,
        dimensions=DIMENSIONS,
        config=EdgeReportConfig(min_trades=MIN_TRADES, recent_min_trades=50),
    )

    gross = table.groupby("strategy_id")["gross_return_pct"].mean()
    print("\nMean GROSS open->close % (before costs):", gross.round(4).to_dict())
    print(
        f"Mean friction %: {(table['gross_return_pct'] - table['net_return_pct']).mean():.4f}"
    )

    print()
    print("=" * 108)
    print(
        f"GAP SCREEN  events {len(table) // 2}  slices {len(report.slices)}  (net of costs)"
    )
    print("-" * 108)
    print(
        f"  {'dimension':<34} {'slice':<30} {'n':>7} {'win%':>6} {'mean%':>7} "
        f"{'ci_low':>7} {'recent':>7}  flag"
    )
    for s in report.slices[: args.top]:
        key = "/".join(map(str, s.key)) if isinstance(s.key, tuple) else str(s.key)
        print(
            f"  {s.dimension:<34} {key:<30} {s.full.n_trades:>7} {s.full.win_rate:>6.1%} "
            f"{s.full.mean_net_return_pct:>7.3f} {s.full.ci_low:>7.3f} "
            f"{s.recent.mean_net_return_pct:>7.3f}  {s.flag.value.upper()}"
        )

    passing = []
    for s in report.slices:
        if s.flag is not EdgeFlag.ROBUST:
            continue
        dims = s.dimension.split("+")
        keys = s.key if isinstance(s.key, tuple) else (s.key,)
        sel = table
        for d, k in zip(dims, keys, strict=True):
            sel = sel[sel[d].astype(str) == str(k)]
        yc = year_consistency(sel)
        if yc >= MIN_YEAR_CONSISTENCY:
            passing.append((s, yc))

    print("-" * 108)
    if passing:
        print(
            f"  PASSING slices (ROBUST + positive in >= {MIN_YEAR_CONSISTENCY:.0%} of years):"
        )
        for s, yc in passing:
            print(
                f"    {s.dimension} = {s.key}  mean {s.full.mean_net_return_pct:.3f}%  years+ {yc:.0%}"
            )
        print("  -> confirm on 5-min bars with 15:15 square-off before any capital.")
    else:
        print("  VERDICT: NO PASS — overnight-gap intraday is dead on this data.")
    print(
        f"  ({len(report.slices)} slices tested: ~{len(report.slices) // 20} expected false passes at 95%)"
    )
    print("=" * 108)


if __name__ == "__main__":
    asyncio.run(main())
