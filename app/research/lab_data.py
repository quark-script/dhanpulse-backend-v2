"""Shared DB loaders for Edge Discovery Lab scripts.

Extracted from scripts/edge_discovery.py so the intraday and swing labs use
one regime-calendar path (the IST-date handling here is easy to get subtly
wrong — see FINDINGS.md for the class of bugs it prevents).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import structlog

from app.backtesting.regime import build_regime_calendar
from app.db.repositories.candle import CandleRepository
from app.db.repositories.stock import StockRepository
from app.db.session import _get_session_factory

if TYPE_CHECKING:
    from datetime import datetime

logger = structlog.get_logger(__name__)

NIFTY_SYMBOL = "NIFTY"
VIX_SYMBOL = "INDIA VIX"
DAILY_INTERVAL = 1440


async def load_symbol_candles(
    candle_repo: CandleRepository,
    stock_id: str,
    start: datetime,
    end: datetime,
    interval: int,
) -> pd.DataFrame:
    candles = await candle_repo.find_by_range(
        stock_id=stock_id, start=start, end=end, interval_minutes=interval
    )
    if not candles:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "timestamp": c.timestamp,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
            }
            for c in candles
        ]
    )


def daily_close_series(df: pd.DataFrame) -> pd.Series:
    """Collapse candles to one close per IST calendar day.

    DB timestamps are tz-aware UTC. Daily (1440) candles anchor at IST
    midnight — which is the *previous* day in UTC — so the IST conversion
    is required to land closes on the right trading day. (5-min bars fall
    inside market hours where UTC and IST dates coincide, so this is a
    no-op for them.)
    """
    idx = pd.to_datetime(df["timestamp"])
    if idx.dt.tz is not None:
        idx = idx.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return (
        df.set_index(idx)["close"]
        .resample("1D")
        .last()
        .dropna()
    )


async def load_regime_calendar(
    start: datetime, end: datetime, interval: int
) -> pd.Series | None:
    """Build the daily regime calendar; None if index data is missing.

    Prefers daily (interval 1440) index candles — Dhan serves those back
    to ~2014, vs ~Aug-2021 for 5-min INDIA VIX — and falls back to
    resampling the strategy-interval candles where daily rows are absent.
    """
    factory = _get_session_factory()
    async with factory() as session:
        stock_repo = StockRepository(session)
        candle_repo = CandleRepository(session)
        daily: dict[str, pd.Series] = {}
        for symbol in (NIFTY_SYMBOL, VIX_SYMBOL):
            stock = await stock_repo.find_by_symbol(symbol)
            if stock is None:
                logger.warning("index_missing", symbol=symbol)
                return None
            df_daily = await load_symbol_candles(
                candle_repo, str(stock.id), start, end, DAILY_INTERVAL
            )
            df_intra = await load_symbol_candles(
                candle_repo, str(stock.id), start, end, interval
            )
            parts = [
                daily_close_series(df) for df in (df_daily, df_intra)
                if not df.empty
            ]
            if not parts:
                logger.warning("index_no_candles", symbol=symbol)
                return None
            # Daily candle wins where both exist (keep="first").
            merged = pd.concat(parts)
            merged = merged[~merged.index.duplicated(keep="first")].sort_index()
            daily[symbol] = merged
    return build_regime_calendar(daily[NIFTY_SYMBOL], daily[VIX_SYMBOL])


async def load_index_daily_close(
    symbol: str, start: datetime, end: datetime
) -> pd.Series | None:
    """Daily close series (IST dates) for an index such as NIFTY / INDIA VIX."""
    factory = _get_session_factory()
    async with factory() as session:
        stock = await StockRepository(session).find_by_symbol(symbol)
        if stock is None:
            logger.warning("index_missing", symbol=symbol)
            return None
        df = await load_symbol_candles(
            CandleRepository(session), str(stock.id), start, end, DAILY_INTERVAL
        )
    return daily_close_series(df) if not df.empty else None
