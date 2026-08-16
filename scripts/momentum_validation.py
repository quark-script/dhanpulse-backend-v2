"""Honest (survivorship-controlled) momentum validation.

Runs the monthly-rebalanced top-N momentum portfolio on the daily closes already
in the DB, TWO ways:

  1. BIASED    — full column universe (today's members applied to all history).
  2. HONEST    — point-in-time NIFTY 200 membership from the niftyhistory.in CSV,
                 so on each rebalance only names that were ACTUALLY in the index
                 as of that date are eligible.

...and prints both against NIFTY buy-and-hold. The gap between BIASED and HONEST
is the survivorship inflation we set out to measure.

Caveat: the DB only holds prices for the *current* 203-name universe, so fully
delisted historical members (the crash ghosts) still lack prices and cannot be
included yet — that residual gap closes when bhavcopy prices are backfilled. The
HONEST run is therefore a lower bound on the correction, already far better than
BIASED.

Run:
  poetry run python scripts/momentum_validation.py \
      --membership-csv /home/vipulchaudhary/Downloads/nifty200_2014-01-01_to_2026-12-31.csv
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime

import pandas as pd
import structlog

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import select  # noqa: E402

from app.db.models.stock import StockModel  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.lab_data import (  # noqa: E402
    DAILY_INTERVAL,
    NIFTY_SYMBOL,
    daily_close_series,
    load_symbol_candles,
)
from app.research.momentum_portfolio import (  # noqa: E402
    MomentumResult,
    build_membership_mask,
    explode_membership_snapshots,
    simulate_momentum_portfolio,
)
from app.research.regime_overlay import (  # noqa: E402
    annualized_sharpe,
    cagr_pct,
    max_drawdown_pct,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--membership-csv", required=True)
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default="2026-12-31")
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--skip", type=int, default=21)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--cost-bps", type=float, default=26.0)
    return p.parse_args()


async def load_price_matrix(
    start: datetime, end: datetime
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (price_matrix[date x symbol closes], nifty_close_series)."""
    factory = _get_session_factory()
    closes: dict[str, pd.Series] = {}
    nifty: pd.Series | None = None
    async with factory() as session:
        result = await session.execute(
            select(StockModel).where(StockModel.is_active.is_(True)).order_by(
                StockModel.symbol
            )
        )
        stocks = list(result.scalars())
        candle_repo = CandleRepository(session)
        for stock in stocks:
            df = await load_symbol_candles(
                candle_repo, str(stock.id), start, end, DAILY_INTERVAL
            )
            if df.empty:
                continue
            s = daily_close_series(df)
            if stock.symbol == NIFTY_SYMBOL:
                nifty = s
            elif not getattr(stock, "is_index", False):
                if len(s) >= 260:
                    closes[stock.symbol] = s
    prices = pd.DataFrame(closes).sort_index()
    if nifty is None:
        nifty = pd.Series(dtype=float)
    return prices, nifty


def _benchmark(nifty: pd.Series, index: pd.DatetimeIndex) -> MomentumResult:
    s = nifty.reindex(index).ffill().dropna()
    eq = (s / s.iloc[0]).to_numpy()
    rets = s.pct_change().fillna(0.0).to_numpy()
    years = (s.index[-1] - s.index[0]).days / 365.25
    return MomentumResult(
        final_equity=float(eq[-1]),
        cagr_pct=cagr_pct(eq, years),
        max_drawdown_pct=max_drawdown_pct(eq),
        sharpe=annualized_sharpe(rets),
        avg_holdings=0.0,
        annual_turnover=0.0,
    )


def _row(label: str, r: MomentumResult) -> str:
    return (
        f"{label:<26} {r.cagr_pct:>7.1f}% {r.max_drawdown_pct:>8.1f}% "
        f"{r.sharpe:>7.2f} {r.final_equity:>8.2f}x {r.avg_holdings:>6.1f} "
        f"{r.annual_turnover:>7.1f}"
    )


async def main() -> None:
    args = parse_args()
    start = datetime.fromisoformat(args.start)
    end = datetime.fromisoformat(args.end)

    print("Loading daily prices from DB ...")
    try:
        prices, nifty = await load_price_matrix(start, end)
    finally:
        await close_engine()

    print(
        f"Price matrix: {prices.shape[1]} symbols x {len(prices)} days "
        f"({prices.index.min().date()} -> {prices.index.max().date()})"
    )

    snapshots = pd.read_csv(args.membership_csv)
    tidy = explode_membership_snapshots(snapshots)
    members = set(tidy["symbol"].unique())
    have = members & set(prices.columns)
    missing = members - set(prices.columns)
    print(
        f"Membership CSV: {len(snapshots)} snapshots, {len(members)} distinct "
        f"member symbols across history."
    )
    print(
        f"  priced (usable): {len(have)}   missing prices (delisted ghosts): "
        f"{len(missing)}"
    )
    if missing:
        print("  e.g. missing:", ", ".join(sorted(missing)[:15]))

    mask = build_membership_mask(
        tidy, pd.DatetimeIndex(prices.index), symbols=list(prices.columns)
    )

    kw = dict(
        lookback=args.lookback, skip=args.skip, top_n=args.top,
        cost_bps=args.cost_bps,
    )
    biased = simulate_momentum_portfolio(prices, **kw)
    honest = simulate_momentum_portfolio(prices, membership=mask, **kw)
    bench = _benchmark(nifty, pd.DatetimeIndex(prices.index)) if len(nifty) else None

    print(
        f"\nMomentum: top-{args.top}, lookback {args.lookback}d skip {args.skip}d, "
        f"monthly rebalance, {args.cost_bps}bps/turnover\n"
    )
    print(f"{'strategy':<26} {'CAGR':>8} {'maxDD':>9} {'Sharpe':>7} "
          f"{'equity':>9} {'holds':>6} {'turn/yr':>7}")
    print("-" * 78)
    if bench:
        print(_row("NIFTY buy & hold", bench))
    print(_row("momentum BIASED", biased))
    print(_row("momentum HONEST (PIT)", honest))
    print("\n(BIASED - HONEST gap = survivorship inflation.)")


if __name__ == "__main__":
    asyncio.run(main())
