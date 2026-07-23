"""CLI: validate the volatility-gated mean-reversion pocket via #36 replay (refs #48).

Runs the mean_reversion strategy through PaperTradingValidator with the
VolatilityRegimeFilter, so the live (gated) path is contrasted against the
backtest (ungated) path over the same backfilled candles. Prints the PnL
comparison — success = gated live PnL is net-positive and beats ungated.

Example:
  uv run python scripts/validate_gated_mean_reversion.py \
    --symbols RELIANCE,INDUSINDBK,ADANIENT,HEROMOTOCO,TRENT \
    --start 2024-04-22 --end 2026-04-20
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta

import structlog

logging.basicConfig(level=logging.INFO, format="%(message)s")
for _noisy in (
    "sqlalchemy.engine",
    "app.strategies",
    "app.backtesting",
    "app.engine",
    "app.indicators",
    "app.features",
    "app.services.risk",
):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

from app.backtesting.comparison import build_default_catalog  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.session import close_engine  # noqa: E402
from app.engine.live.score_filter import VolatilityRegimeFilter  # noqa: E402
from app.engine.live.validation import PaperTradingValidator  # noqa: E402
from scripts.edge_discovery import load_candles, load_regime_calendar  # noqa: E402

logger = structlog.get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    end = datetime.now(IST).date()
    start = end - timedelta(days=365 * 2)
    p.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=["RELIANCE", "INDUSINDBK", "ADANIENT", "HEROMOTOCO", "TRENT"],
    )
    p.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(start, datetime.min.time(), tzinfo=IST),
    )
    p.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(end, datetime.min.time(), tzinfo=IST),
    )
    p.add_argument("--interval", type=int, default=5)
    p.add_argument("--min-atr-pct", type=float, default=0.30)
    return p.parse_args()


async def main() -> None:
    setup_logging()
    set_correlation_id()
    args = parse_args()

    candles = await load_candles(args.symbols, args.start, args.end, args.interval)
    if not candles:
        print("No candles loaded — nothing to validate.")
        await close_engine()
        return
    regime_calendar = await load_regime_calendar(
        args.start, args.end, args.interval
    )
    await close_engine()

    if regime_calendar is None:
        print("No regime calendar (need NIFTY + INDIA VIX candles).")
        return

    gate = VolatilityRegimeFilter(regime_calendar, min_atr_pct=args.min_atr_pct)
    validator = PaperTradingValidator(
        strategy_factory=lambda: build_default_catalog().get("mean_reversion"),
        score_filter=gate,
    )
    report = await validator.validate(candles)
    c = report.comparison

    print()
    print("=" * 78)
    print("GATED MEAN-REVERSION VALIDATION (#48) — replay")
    print("=" * 78)
    print(
        f"  window: {args.start.date()} -> {args.end.date()}  "
        f"symbols={len(candles)}  min_atr_pct={args.min_atr_pct}"
    )
    print("-" * 78)
    print(
        f"  GATED   (live):     {c.live.trades:>4} trades  "
        f"pnl={c.live.total_pnl:>14,.0f}  win={c.live.win_rate:.1%}"
    )
    print(
        f"  UNGATED (backtest): {c.backtest.trades:>4} trades  "
        f"pnl={c.backtest.total_pnl:>14,.0f}  win={c.backtest.win_rate:.1%}"
    )
    print("-" * 78)
    verdict = (
        "PASS — gated net-positive and beats ungated"
        if c.live.total_pnl > 0 and c.live.total_pnl > c.backtest.total_pnl
        else "REVIEW — gate did not clear the bar"
    )
    print(f"  RESULT: {verdict}")
    print("=" * 78)


if __name__ == "__main__":
    asyncio.run(main())
