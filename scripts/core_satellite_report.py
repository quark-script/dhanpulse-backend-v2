"""CLI: core-satellite report — regime core + pullback satellite (#58).

Builds the regime-scaled index core and the swing_pullback satellite, then
blends them at several core/satellite splits and compares to buy-and-hold and
core-alone. Answers: does the edge add value ON TOP of the risk-managed core?

Run: .venv/bin/python scripts/core_satellite_report.py
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

import pandas as pd
import structlog

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from sqlalchemy import select  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.models.stock import StockModel  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.core_satellite import blend_core_satellite  # noqa: E402
from app.research.lab_data import (  # noqa: E402
    DAILY_INTERVAL,
    load_regime_calendar,
    load_symbol_candles,
)
from app.research.regime_overlay import (  # noqa: E402
    RegimeExposure,
    simulate_regime_overlay,
)
from app.research.swing_portfolio import simulate_portfolio  # noqa: E402
from app.research.swing_sim import simulate_symbol  # noqa: E402
from app.strategies.swing.signals import PULLBACK, pullback_signals  # noqa: E402

logger = structlog.get_logger(__name__)

INDEX_SYMBOL = "NIFTY"
CORE_EXPOSURE = RegimeExposure(
    {"bull": 1.0, "range": 0.75, "volatile": 0.5, "bear": 0.0}
)


async def _load(start: datetime, end: datetime):
    calendar = await load_regime_calendar(start, end, DAILY_INTERVAL)
    if calendar is None:
        raise SystemExit("No regime calendar — backfill index/VIX daily data.")
    factory = _get_session_factory()
    async with factory() as session:
        cr = CandleRepository(session)
        idx = await StockRepository(session).find_by_symbol(INDEX_SYMBOL)
        index_df = await load_symbol_candles(cr, str(idx.id), start, end, DAILY_INTERVAL)
        stocks = list(
            (
                await session.execute(
                    select(StockModel)
                    .where(StockModel.is_index.is_(False), StockModel.is_active.is_(True))
                    .order_by(StockModel.symbol)
                )
            ).scalars()
        )
        frames = {}
        for st in stocks:
            df = await load_symbol_candles(cr, str(st.id), start, end, DAILY_INTERVAL)
            if len(df) >= 260:
                frames[st.symbol] = df
    ist = pd.to_datetime(index_df["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    index_df = index_df.assign(
        regime=ist.dt.date.map(
            lambda d: str(calendar.get(d)) if calendar.get(d) is not None else "unknown"
        )
    ).sort_values("timestamp").reset_index(drop=True)
    return index_df, frames


def _pullback_trades(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict] = []
    for sym, df in frames.items():
        rows += simulate_symbol(df, pullback_signals(df), PULLBACK, sym)
    t = pd.DataFrame(rows)
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True)
    t["exit_timestamp"] = pd.to_datetime(t["exit_timestamp"], utc=True)
    return t


async def main() -> None:
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")

    start, end = datetime(2014, 1, 1, tzinfo=IST), datetime(2026, 7, 21, tzinfo=IST)
    try:
        index_df, frames = await _load(start, end)
    finally:
        await close_engine()
    print(f"loaded index ({len(index_df)} days) + {len(frames)} stock frames")

    buy_hold = simulate_regime_overlay(
        index_df, RegimeExposure({}), cash_annual_yield_pct=0.0, rebalance_cost_bps=0.0
    )
    core = simulate_regime_overlay(index_df, CORE_EXPOSURE)
    sat = simulate_portfolio(_pullback_trades(frames), max_positions=10)

    print("\n=== components ===")
    print(f"  buy-hold        CAGR={buy_hold.cagr_pct:>5.1f}% maxDD={buy_hold.max_drawdown_pct:>5.1f}% Sharpe={buy_hold.sharpe:>4.2f}")
    print(f"  regime core     CAGR={core.cagr_pct:>5.1f}% maxDD={core.max_drawdown_pct:>5.1f}% Sharpe={core.sharpe:>4.2f}")
    print(f"  pullback sat    CAGR={sat.cagr_pct:>5.1f}% maxDD={sat.max_drawdown_pct:>5.1f}% (standalone, capacity-capped)")

    core_dates = index_df["timestamp"].to_numpy()
    print("\n=== core + pullback-satellite blends (vs core-alone Sharpe) ===")
    print(f"  {'core / satellite':<20} {'CAGR':>6} {'maxDD':>7} {'Sharpe':>7}")
    for w in [1.0, 0.9, 0.8, 0.7]:
        b = blend_core_satellite(
            core_dates, core.equity_curve, sat.equity_dates, sat.equity_curve,
            core_weight=w,
        )
        tag = f"{w:.0%} / {1 - w:.0%}"
        print(f"  {tag:<20} {b.cagr_pct:>5.1f}% {b.max_drawdown_pct:>6.1f}% {b.sharpe:>7.2f}")


if __name__ == "__main__":
    asyncio.run(main())
