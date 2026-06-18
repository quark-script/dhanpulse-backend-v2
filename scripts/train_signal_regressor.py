"""CLI: train the LightGBM signal return regressor on real backfilled candles.

Mirrors train_signal_classifier.py but trains a regressor predicting the
continuous net_return_pct of a signal instead of a binary label.

Spec note (issue #27): trains on net_return_pct, not "net_return_15m" —
no such column exists in the dataset schema. net_return_pct is the
realized return after the backtest engine's own exit logic (stop-loss,
target, or forced exit at 15:15), not a fixed 15-minute horizon.

Examples:
  uv run python scripts/train_signal_regressor.py \
    --symbols RELIANCE --start 2025-10-01 --end 2026-04-20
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
from app.ml.experiments.signal_regressor_experiment import (  # noqa: E402
    RegressorExperimentConfig,
    SignalRegressorExperiment,
)
from app.ml.models.lgbm_regressor import LGBMRegressorParams  # noqa: E402
from app.ml.training.signal_regressor_trainer import (  # noqa: E402
    RegressorTrainingResult,
    SignalRegressorTrainer,
)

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
    parser.add_argument("--interval", type=int, default=5, help="Candle interval in minutes")
    parser.add_argument("--train-days", type=int, default=180, help="Walk-forward train window")
    parser.add_argument("--val-days", type=int, default=30, help="Walk-forward validation window")
    parser.add_argument("--n-estimators", type=int, default=300, help="LightGBM trees")
    parser.add_argument(
        "--min-profit-pct",
        type=float,
        default=0.0,
        help="Dataset label threshold, unused by the regressor but kept for "
        "build_dataset() parity with the classifier script",
    )
    return parser.parse_args()


async def load_candles(
    symbols: list[str],
    start: datetime,
    end: datetime,
    interval: int,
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


def _print_result(result: RegressorTrainingResult) -> None:
    print()
    print("=" * 60)
    print("Walk-forward results (regressor)")
    print("=" * 60)
    summary = result.summary()
    for key, value in summary.items():
        print(f"  {key}: {value:.4f}")

    print()
    print("Per-fold:")
    print(f"  {'fold':>4} {'train':>7} {'val':>6} {'mae':>7} {'rmse':>7} {'r2':>7} {'spearman':>9} {'dir_acc':>8}")
    for fold in result.folds:
        r2_s = f"{fold.r2:.3f}" if fold.r2 is not None else "  -- "
        sp_s = f"{fold.spearman:.3f}" if fold.spearman is not None else "  -- "
        print(
            f"  {fold.fold:>4d} {fold.train_size:>7d} {fold.val_size:>6d} "
            f"{fold.mae:>7.4f} {fold.rmse:>7.4f} {r2_s:>7s} {sp_s:>9s} {fold.directional_accuracy:>8.3f}"
        )

    print()
    print("Top 10 features (mean gain):")
    top = result.feature_importance_mean.head(10)
    for name, gain in top.items():
        print(f"  {name:<30s} {gain:>10.2f}")
    print("=" * 60)


def train(
    df: pd.DataFrame,
    train_days: int,
    val_days: int,
    n_estimators: int,
) -> RegressorTrainingResult:
    splitter = WalkForwardSplitter(train_days=train_days, val_days=val_days, purge_days=1)
    trainer = SignalRegressorTrainer(
        splitter=splitter,
        params=LGBMRegressorParams(n_estimators=n_estimators),
    )
    experiment = SignalRegressorExperiment(
        trainer=trainer,
        config=RegressorExperimentConfig(),
    )
    run_id, result = experiment.run(df)
    print(f"MLflow run_id: {run_id}")
    _print_result(result)
    return result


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

    dataset = build_dataset(candles_by_symbol, min_profit_pct=args.min_profit_pct)
    logger.info("dataset_built", signals=len(dataset), elapsed_s=round(time.monotonic() - t0, 1))

    if dataset.empty:
        raise SystemExit("Dataset is empty — strategies produced no signals")

    train(dataset, train_days=args.train_days, val_days=args.val_days, n_estimators=args.n_estimators)
    logger.info("total_done", elapsed_s=round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
