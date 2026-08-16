"""Virtual paper-trading book for the weekly news+formula swing system.

Logs proposed weekly trades as OPEN paper positions in the existing paper_trades
table (run_id = "weekly_news_swing"), and shows the current book. No real orders,
no broker, no money — just a tracked record so we can measure the system live.

  # log this week's picks (repeatable --pick SYMBOL:QTY:ENTRY)
  poetry run python scripts/paper_book.py open \
      --pick CGPOWER:9:890 --pick ABB:1:7650 --pick BHEL:19:421

  # show the book (open + closed), with live P&L if prices are in the DB
  poetry run python scripts/paper_book.py status
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import select  # noqa: E402

from app.core.constants import IST  # noqa: E402
from app.db.models.paper_trade import PaperTradeModel  # noqa: E402
from app.db.models.stock import StockModel  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.lab_data import (  # noqa: E402
    DAILY_INTERVAL,
    daily_close_series,
    load_symbol_candles,
)

RUN_ID = "weekly_news_swing"
STRATEGY = "news_momentum"


async def cmd_open(picks: list[str]) -> None:
    factory = _get_session_factory()
    async with factory() as session:
        for spec in picks:
            symbol, qty, entry = spec.split(":")
            session.add(PaperTradeModel(
                run_id=RUN_ID, symbol=symbol.upper(), side="BUY",
                quantity=int(qty), entry_price=float(entry),
                strategy_id=STRATEGY, opened_at=datetime.now(IST),
            ))
        await session.commit()
    await close_engine()
    print(f"Logged {len(picks)} paper trade(s) to run '{RUN_ID}'.")


async def cmd_close(symbol: str, exit_price: float) -> None:
    factory = _get_session_factory()
    async with factory() as session:
        open_trades = list((await session.execute(
            select(PaperTradeModel).where(
                PaperTradeModel.run_id == RUN_ID,
                PaperTradeModel.symbol == symbol.upper(),
                PaperTradeModel.closed_at.is_(None),
            )
        )).scalars())
        for t in open_trades:
            t.exit_price = exit_price
            t.pnl = (exit_price - t.entry_price) * t.quantity
            t.pnl_pct = (exit_price / t.entry_price - 1) * 100
            t.closed_at = datetime.now(IST)
        await session.commit()
    await close_engine()
    print(f"Closed {len(open_trades)} {symbol.upper()} position(s) at {exit_price}.")


async def _last_close(session, symbol: str) -> float | None:
    stock = (await session.execute(
        select(StockModel).where(StockModel.symbol == symbol)
    )).scalar_one_or_none()
    if stock is None:
        return None
    df = await load_symbol_candles(
        CandleRepository(session), str(stock.id),
        datetime(2024, 1, 1), datetime.now(), DAILY_INTERVAL,
    )
    if df.empty:
        return None
    s = daily_close_series(df)
    return float(s.iloc[-1]) if len(s) else None


async def cmd_status() -> None:
    factory = _get_session_factory()
    async with factory() as session:
        trades = list((await session.execute(
            select(PaperTradeModel).where(PaperTradeModel.run_id == RUN_ID)
            .order_by(PaperTradeModel.opened_at)
        )).scalars())
        prices = {}
        for t in trades:
            if t.closed_at is None and t.symbol not in prices:
                prices[t.symbol] = await _last_close(session, t.symbol)
    await close_engine()

    if not trades:
        print("No paper trades logged yet.")
        return

    print(f"\nPaper book '{RUN_ID}'  ({len(trades)} trades)\n")
    print(f"{'symbol':<12}{'qty':>4}{'entry':>10}{'last':>10}"
          f"{'P&L%':>8}{'P&L Rs':>10}  status")
    print("-" * 66)
    total = 0.0
    for t in trades:
        if t.closed_at is not None:
            pnl_pct, pnl, last, st = t.pnl_pct or 0, t.pnl or 0, t.exit_price, "CLOSED"
        else:
            last = prices.get(t.symbol)
            if last is None:
                pnl_pct = pnl = 0.0
                st = "OPEN (no price)"
            else:
                pnl = (last - t.entry_price) * t.quantity
                pnl_pct = (last / t.entry_price - 1) * 100
                st = "OPEN"
        total += pnl
        lp = f"{last:>10.1f}" if last is not None else f"{'-':>10}"
        print(f"{t.symbol:<12}{t.quantity:>4}{t.entry_price:>10.1f}{lp}"
              f"{pnl_pct:>8.1f}{pnl:>10.0f}  {st}")
    print("-" * 66)
    print(f"{'TOTAL unrealized/realized P&L (Rs)':<50}{total:>10.0f}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    op = sub.add_parser("open")
    op.add_argument("--pick", action="append", required=True,
                    help="SYMBOL:QTY:ENTRY (repeatable)")
    cl = sub.add_parser("close")
    cl.add_argument("--symbol", required=True)
    cl.add_argument("--exit", type=float, required=True, dest="exit_price")
    sub.add_parser("status")
    args = p.parse_args()
    if args.cmd == "open":
        asyncio.run(cmd_open(args.pick))
    elif args.cmd == "close":
        asyncio.run(cmd_close(args.symbol, args.exit_price))
    else:
        asyncio.run(cmd_status())


if __name__ == "__main__":
    main()
