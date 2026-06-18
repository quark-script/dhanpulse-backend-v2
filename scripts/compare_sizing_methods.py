"""CLI: compare position sizing methods in a shared-capital backtest (issue #32).

Runs the default strategy catalog across all given symbols through the
portfolio-level backtester once per sizing method — FixedQuantity (control),
FixedFractional, ATRBased, and Kelly — sharing one capital pool per run, and
reports final capital / drawdown / trade count for each.

KellySizer's win_rate and win_loss_ratio aren't known up front; they're
estimated from a baseline FixedQuantity pass over the same data before
building the KellySizer instance.

Example:
  uv run python scripts/compare_sizing_methods.py \
    --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK \
    --start 2024-04-22 --end 2026-04-20
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from datetime import datetime, timedelta

import pandas as pd
import structlog

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
logging.getLogger("app.strategies").setLevel(logging.WARNING)
logging.getLogger("app.backtesting").setLevel(logging.WARNING)

from app.backtesting.comparison import build_default_catalog  # noqa: E402
from app.backtesting.portfolio_engine import (  # noqa: E402
    PortfolioBacktestEngine,
    PortfolioBacktestResult,
    SymbolSpec,
)
from app.backtesting.position_sizing import (  # noqa: E402
    ATRBasedSizer,
    FixedFractionalSizer,
    FixedQuantitySizer,
    KellySizer,
    PositionSizer,
)
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402

logger = structlog.get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_end = datetime.now(IST).date()
    default_start = default_end - timedelta(days=365 * 2)

    parser.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"],
    )
    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_start, datetime.min.time(), tzinfo=IST),
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_end, datetime.min.time(), tzinfo=IST),
    )
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--initial-capital", type=float, default=1_000_000.0)
    return parser.parse_args()


async def load_candles(
    symbols: list[str], start: datetime, end: datetime, interval: int
) -> dict[str, pd.DataFrame]:
    factory = _get_session_factory()
    out: dict[str, pd.DataFrame] = {}
    async with factory() as session:
        stock_repo = StockRepository(session)
        candle_repo = CandleRepository(session)
        for symbol in symbols:
            stock = await stock_repo.find_by_symbol(symbol)
            if stock is None:
                logger.warning("symbol_not_in_db", symbol=symbol)
                continue
            candles = await candle_repo.find_by_range(
                stock_id=str(stock.id), start=start, end=end, interval_minutes=interval
            )
            if not candles:
                logger.warning("no_candles", symbol=symbol)
                continue
            out[symbol] = pd.DataFrame(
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
            logger.info("loaded", symbol=symbol, rows=len(out[symbol]))
    return out


def build_symbol_specs(candles_by_symbol: dict[str, pd.DataFrame]) -> list[SymbolSpec]:
    """One SymbolSpec per (symbol, strategy) pair, all sharing one capital pool."""
    catalog = build_default_catalog()
    specs = []
    for symbol, candles in candles_by_symbol.items():
        for strategy_id in catalog.list_ids():
            strategy = catalog.get(strategy_id)
            specs.append(SymbolSpec(symbol=f"{symbol}:{strategy_id}", candles=candles, strategy=strategy))
    return specs


def estimate_kelly_inputs(baseline: PortfolioBacktestResult) -> tuple[float, float]:
    """win_rate and win_loss_ratio estimated from a baseline run's trades."""
    trades = baseline.trades
    if not trades:
        return 0.0, 1.0
    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [abs(t.net_pnl) for t in trades if t.net_pnl < 0]
    win_rate = len(wins) / len(trades)
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 1.0
    return win_rate, win_loss_ratio


def _print_results(results: dict[str, PortfolioBacktestResult]) -> None:
    print()
    print("=" * 90)
    print("Position sizing comparison")
    print("=" * 90)
    rows = []
    for name, result in results.items():
        m = result.metrics
        rows.append(
            {
                "sizer": name,
                "trades": m.total_trades if m else 0,
                "final_capital": round(result.final_capital, 2),
                "return_pct": round(
                    (result.final_capital / result.initial_capital - 1) * 100, 2
                ),
                "win_rate": round(m.win_rate, 1) if m else 0.0,
                "max_dd_pct": round(m.max_drawdown_pct, 2) if m else 0.0,
                "sharpe": m.sharpe_approx if m else 0.0,
            }
        )
    print(pd.DataFrame(rows).set_index("sizer").to_string())


async def main() -> None:
    args = parse_args()
    setup_logging("development")
    set_correlation_id()

    if args.start >= args.end:
        raise SystemExit(f"--start {args.start.date()} must be before --end {args.end.date()}")

    t0 = time.monotonic()
    try:
        candles_by_symbol = await load_candles(args.symbols, args.start, args.end, args.interval)
    finally:
        await close_engine()

    if not candles_by_symbol:
        raise SystemExit("No candles loaded — check symbols and date range")

    specs = build_symbol_specs(candles_by_symbol)
    logger.info("specs_built", n_specs=len(specs), elapsed_s=round(time.monotonic() - t0, 1))

    baseline_engine = PortfolioBacktestEngine(
        sizer=FixedQuantitySizer(quantity=10), initial_capital=args.initial_capital
    )
    baseline_result = baseline_engine.run(specs)
    win_rate, win_loss_ratio = estimate_kelly_inputs(baseline_result)
    logger.info("kelly_inputs_estimated", win_rate=round(win_rate, 3), win_loss_ratio=round(win_loss_ratio, 3))

    sizers: dict[str, PositionSizer] = {
        "fixed_quantity": FixedQuantitySizer(quantity=10),
        "fixed_fractional": FixedFractionalSizer(risk_pct=1.0, max_capital_pct=20.0),
        "atr_based": ATRBasedSizer(risk_pct=1.0, atr_multiple=2.0, max_capital_pct=20.0),
        "kelly": KellySizer(
            win_rate=win_rate, win_loss_ratio=win_loss_ratio,
            safety_fraction=0.5, max_capital_pct=20.0,
        ),
    }

    results: dict[str, PortfolioBacktestResult] = {"fixed_quantity": baseline_result}
    for name, sizer in sizers.items():
        if name == "fixed_quantity":
            continue
        t_sizer = time.monotonic()
        engine = PortfolioBacktestEngine(sizer=sizer, initial_capital=args.initial_capital)
        results[name] = engine.run(specs)
        logger.info("sizer_run_done", sizer=name, elapsed_s=round(time.monotonic() - t_sizer, 1))

    _print_results(results)
    logger.info("total_done", elapsed_s=round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
