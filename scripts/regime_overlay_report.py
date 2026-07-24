"""CLI: regime-scaled index core — report + walk-forward validation (#58).

Loads daily index candles + the regime calendar, runs the regime-scaled
overlay against buy-and-hold, and walk-forward-validates the exposure weights:
choose the best exposure on a training window, then measure it on the following
(unseen) window. If the chosen weights only work in-sample, the out-of-sample
Sharpe will give it away.

Run: .venv/bin/python scripts/regime_overlay_report.py
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from datetime import datetime

import pandas as pd
import structlog

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from app.core.config import settings  # noqa: E402
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.research.lab_data import (  # noqa: E402
    DAILY_INTERVAL,
    load_regime_calendar,
    load_symbol_candles,
)
from app.research.regime_overlay import (  # noqa: E402
    RegimeExposure,
    simulate_regime_overlay,
)

logger = structlog.get_logger(__name__)

INDEX_SYMBOL = "NIFTY"
# Candidate weights per regime for the walk-forward grid search.
RANGE_GRID = [0.5, 0.75, 1.0]
VOL_GRID = [0.25, 0.5, 0.75]
# bull is always 1.0 (fully invested in a confirmed uptrend); bear always 0.0.


async def _load_index_with_regime(
    start: datetime, end: datetime
) -> pd.DataFrame:
    calendar = await load_regime_calendar(start, end, DAILY_INTERVAL)
    if calendar is None:
        raise SystemExit("No regime calendar — is the index/VIX daily data backfilled?")
    factory = _get_session_factory()
    async with factory() as session:
        stock = await StockRepository(session).find_by_symbol(INDEX_SYMBOL)
        if stock is None:
            raise SystemExit(f"{INDEX_SYMBOL} not in DB")
        df = await load_symbol_candles(
            CandleRepository(session), str(stock.id), start, end, DAILY_INTERVAL
        )
    ist_dates = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    df = df.assign(
        regime=ist_dates.dt.date.map(
            lambda d: str(calendar.get(d)) if calendar.get(d) is not None else "unknown"
        )
    ).sort_values("timestamp").reset_index(drop=True)
    return df


def _exposure(range_w: float, vol_w: float) -> RegimeExposure:
    return RegimeExposure(
        {"bull": 1.0, "range": range_w, "volatile": vol_w, "bear": 0.0}
    )


def _fmt(label: str, r) -> str:
    return (
        f"  {label:<30} CAGR={r.cagr_pct:>5.1f}%  maxDD={r.max_drawdown_pct:>5.1f}%  "
        f"Sharpe={r.sharpe:>4.2f}  avgExpo={r.avg_exposure:>4.0%}  turn={r.annual_turnover:>4.1f}x"
    )


def _best_by_sharpe(df: pd.DataFrame) -> tuple[float, float]:
    best, best_sharpe = (0.75, 0.5), -1e9
    for rw, vw in itertools.product(RANGE_GRID, VOL_GRID):
        r = simulate_regime_overlay(df, _exposure(rw, vw))
        if r.sharpe > best_sharpe:
            best, best_sharpe = (rw, vw), r.sharpe
    return best


async def main() -> None:
    setup_logging(settings.environment)
    set_correlation_id()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set in .env")

    start = datetime(2014, 1, 1, tzinfo=IST)
    end = datetime(2026, 7, 21, tzinfo=IST)
    try:
        df = await _load_index_with_regime(start, end)
    finally:
        await close_engine()

    print(f"\nNIFTY daily rows: {len(df)}  regimes: {df.regime.value_counts().to_dict()}")

    buy_hold = simulate_regime_overlay(
        df, RegimeExposure({}), cash_annual_yield_pct=0.0, rebalance_cost_bps=0.0
    )
    tuned = simulate_regime_overlay(df, _exposure(0.75, 0.5))
    ex_bear = simulate_regime_overlay(df, RegimeExposure({"bull": 1.0, "range": 1.0, "volatile": 1.0, "bear": 0.0}))

    print("\n=== FULL PERIOD (net of 5bps rebalance cost, cash @6%) ===")
    print(_fmt("buy-and-hold", buy_hold))
    print(_fmt("ex-bear only (un-tuned 0/1)", ex_bear))
    print(_fmt("graded (bull1/range.75/vol.5)", tuned))

    # Walk-forward: 4 folds. Train weights on [0..k], test on the next block.
    print("\n=== WALK-FORWARD (train weights -> test on unseen next block) ===")
    n = len(df)
    n_folds = 4
    fold = n // (n_folds + 1)  # first block trains, then roll forward
    for k in range(1, n_folds + 1):
        train = df.iloc[: fold * k].reset_index(drop=True)
        test = df.iloc[fold * k : fold * (k + 1)].reset_index(drop=True)
        if len(test) < 30:
            continue
        rw, vw = _best_by_sharpe(train)
        test_overlay = simulate_regime_overlay(test, _exposure(rw, vw))
        test_bh = simulate_regime_overlay(
            test, RegimeExposure({}), cash_annual_yield_pct=0.0, rebalance_cost_bps=0.0
        )
        span = (
            f"{pd.Timestamp(test.timestamp.iloc[0]).date()}"
            f"..{pd.Timestamp(test.timestamp.iloc[-1]).date()}"
        )
        print(f"\n  fold {k}: trained weights range={rw} vol={vw}  | test {span}")
        print(_fmt("    test buy-and-hold", test_bh))
        print(_fmt("    test regime-scaled", test_overlay))


if __name__ == "__main__":
    asyncio.run(main())
