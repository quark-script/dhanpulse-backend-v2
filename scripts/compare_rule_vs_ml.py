"""CLI: compare rule-only vs ML-filtered trading performance (closes #29).

Runs the same walk-forward training pipeline used for the LightGBM signal
classifier (issue #26), then compares out-of-fold performance for two
variants:
  - rule_only:    every signal the strategies generate is taken
  - ml_filtered:  only signals with a calibrated ML score >= threshold

This answers the core Phase 5 question: does filtering rule-based signals
through the trained classifier actually improve trading performance
(win rate, expectancy, profit factor, drawdown), not just AUC.

Example:
  uv run python scripts/compare_rule_vs_ml.py \
    --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK,SBIN,KOTAKBANK,LT,AXISBANK,BHARTIARTL \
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
from app.core.constants import IST  # noqa: E402
from app.core.logging import set_correlation_id, setup_logging  # noqa: E402
from app.db.repositories.candle import CandleRepository  # noqa: E402
from app.db.repositories.stock import StockRepository  # noqa: E402
from app.db.session import _get_session_factory, close_engine  # noqa: E402
from app.ml.dataset.signal_dataset import (  # noqa: E402
    SignalDatasetBuilder,
    SignalDatasetConfig,
)
from app.ml.dataset.splitter import WalkForwardSplitter  # noqa: E402
from app.ml.evaluation.comparison import (  # noqa: E402
    compare_by_strategy,
    compare_rule_vs_ml,
)
from app.ml.models.lgbm_classifier import LGBMParams  # noqa: E402
from app.ml.training.signal_classifier_trainer import SignalClassifierTrainer  # noqa: E402

logger = structlog.get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_end = datetime.now(IST).date()
    default_start = default_end - timedelta(days=365 * 2)

    parser.add_argument(
        "--symbols",
        type=lambda s: [x.strip().upper() for x in s.split(",") if x.strip()],
        default=["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"],
        help="Comma-separated symbols (default: top 5 NIFTY)",
    )
    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_start, datetime.min.time(), tzinfo=IST),
        help="Start date YYYY-MM-DD (default: 2 years ago)",
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=IST),
        default=datetime.combine(default_end, datetime.min.time(), tzinfo=IST),
        help="End date YYYY-MM-DD (default: today)",
    )
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--train-days", type=int, default=180)
    parser.add_argument("--val-days", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=1500)
    parser.add_argument("--min-profit-pct", type=float, default=0.0)
    parser.add_argument(
        "--thresholds",
        type=lambda s: tuple(float(x) for x in s.split(",")),
        default=(0.3, 0.4, 0.5, 0.6, 0.7),
        help="Comma-separated ML score thresholds to test (default: 0.3,0.4,0.5,0.6,0.7)",
    )
    parser.add_argument(
        "--by-strategy",
        action="store_true",
        help="Also print a per-strategy breakdown at threshold=0.5",
    )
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
                stock_id=str(stock.id),
                start=start,
                end=end,
                interval_minutes=interval,
            )
            if not candles:
                logger.warning("no_candles", symbol=symbol)
                continue
            df = pd.DataFrame(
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
            out[symbol] = df
            logger.info("loaded", symbol=symbol, rows=len(df))
    return out


def build_dataset(
    candles_by_symbol: dict[str, pd.DataFrame], min_profit_pct: float = 0.0
) -> pd.DataFrame:
    catalog = build_default_catalog()
    strategies = [catalog.get(sid) for sid in catalog.list_ids()]
    config = SignalDatasetConfig(min_profit_pct=min_profit_pct)
    builder = SignalDatasetBuilder(strategies=strategies, config=config)
    return builder.build_from_multiple(candles_by_symbol)


def _print_table(df: pd.DataFrame, title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)
    cols = [
        "total_trades",
        "expectancy",
        "profit_factor",
        "win_rate",
        "avg_win_loss_ratio",
        "max_drawdown_pct",
        "sharpe_ratio",
    ]
    print(df[cols].to_string())
    print("=" * 100)


async def main() -> None:
    args = parse_args()
    setup_logging("development")
    set_correlation_id()

    if args.start >= args.end:
        raise SystemExit(f"--start must be before --end")

    t0 = time.monotonic()
    try:
        candles_by_symbol = await load_candles(
            args.symbols, args.start, args.end, args.interval
        )
    finally:
        await close_engine()

    if not candles_by_symbol:
        raise SystemExit("No candles loaded — check symbols and date range")

    dataset = build_dataset(candles_by_symbol, min_profit_pct=args.min_profit_pct)
    if dataset.empty:
        raise SystemExit("Dataset is empty — strategies produced no signals")
    logger.info(
        "dataset_built",
        signals=len(dataset),
        elapsed_s=round(time.monotonic() - t0, 1),
    )

    splitter = WalkForwardSplitter(
        train_days=args.train_days, val_days=args.val_days, purge_days=1
    )
    trainer = SignalClassifierTrainer(
        splitter=splitter, params=LGBMParams(n_estimators=args.n_estimators)
    )
    result = trainer.train(dataset)
    logger.info("training_done", num_folds=len(result.folds))

    report = compare_rule_vs_ml(result.oof_predictions, thresholds=args.thresholds)
    _print_table(report, "Rule-only vs ML-filtered — out-of-fold performance")

    if args.by_strategy:
        by_strategy = compare_by_strategy(result.oof_predictions, threshold=0.5)
        print()
        print("Per-strategy breakdown (threshold=0.5):")
        print(
            by_strategy[
                ["strategy_id", "variant", "total_trades", "win_rate", "profit_factor", "expectancy"]
            ].to_string(index=False)
        )

    logger.info("total_done", elapsed_s=round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
