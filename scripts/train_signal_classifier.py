"""CLI: train the LightGBM signal classifier on real backfilled candles.

Loads 5-min candles from the DB, builds a per-signal dataset using the
default strategy catalog (ORB, trend, mean-reversion, indicator blend),
runs walk-forward training, and prints out-of-fold metrics.

Examples:
  # Quick smoke on 1 symbol, last 6 months
  uv run python scripts/train_signal_classifier.py \
    --symbols RELIANCE --start 2025-10-01 --end 2026-04-20

  # Full multi-symbol run with default 2yr window
  uv run python scripts/train_signal_classifier.py \
    --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any
import logging
import time
from datetime import datetime, timedelta

import pandas as pd
import structlog

# Configure stdlib logging so structlog output is visible.
logging.basicConfig(level=logging.INFO, format="%(message)s")
# Silence noisy loggers before app.* imports trigger engine init.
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
from app.ml.experiments.signal_classifier_experiment import (  # noqa: E402
    ExperimentConfig,
    SignalClassifierExperiment,
)
from app.ml.models.lgbm_classifier import LGBMParams  # noqa: E402
from app.ml.training.signal_classifier_trainer import (  # noqa: E402
    SignalClassifierTrainer,
    TrainingResult,
)

TUNING_GRID: list[dict[str, float | int]] = [
    {"learning_rate": lr, "num_leaves": nl}
    for lr in (0.03, 0.05, 0.08)
    for nl in (15, 31, 63)
]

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
    parser.add_argument(
        "--interval",
        type=int,
        default=5,
        help="Candle interval in minutes (default: 5)",
    )
    parser.add_argument(
        "--train-days",
        type=int,
        default=180,
        help="Walk-forward train window in days (default: 180)",
    )
    parser.add_argument(
        "--val-days",
        type=int,
        default=30,
        help="Walk-forward validation window in days (default: 30)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=300,
        help="LightGBM trees (default: 300)",
    )
    parser.add_argument(
        "--min-profit-pct",
        type=float,
        default=0.0,
        help="Label threshold: net_return_pct must exceed this to count as a win (default: 0.0)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run a learning_rate x num_leaves grid search instead of a single training run",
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


def _print_result(result: TrainingResult) -> None:
    print()
    print("=" * 60)
    print("Walk-forward results")
    print("=" * 60)
    summary = result.summary()
    for key, value in summary.items():
        print(f"  {key}: {value:.4f}")

    print()
    print("Per-fold:")
    print(f"  {'fold':>4} {'train':>7} {'val':>6} {'auc':>7} {'logloss':>8} {'brier':>7} {'p@10%':>7}")
    for fold in result.folds:
        auc_s = f"{fold.auc:.3f}" if fold.auc is not None else "  -- "
        prec_s = (
            f"{fold.precision_at_top_decile:.3f}"
            if fold.precision_at_top_decile is not None
            else "  -- "
        )
        print(
            f"  {fold.fold:>4d} {fold.train_size:>7d} {fold.val_size:>6d} "
            f"{auc_s:>7s} {fold.log_loss:>8.4f} {fold.brier:>7.4f} {prec_s:>7s}"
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
    min_profit_pct: float,
) -> None:
    splitter = WalkForwardSplitter(
        train_days=train_days, val_days=val_days, purge_days=1
    )
    trainer = SignalClassifierTrainer(
        splitter=splitter,
        params=LGBMParams(n_estimators=n_estimators),
    )
    experiment = SignalClassifierExperiment(
        trainer=trainer,
        config=ExperimentConfig(
            tags={"min_profit_pct": str(min_profit_pct)},
        ),
    )
    run_id, result = experiment.run(df)
    print(f"MLflow run_id: {run_id}")
    _print_result(result)


def tune(
    df: pd.DataFrame,
    train_days: int,
    val_days: int,
    n_estimators: int,
    min_profit_pct: float,
) -> None:
    """Grid search learning_rate x num_leaves, logging each run to MLflow."""
    splitter = WalkForwardSplitter(
        train_days=train_days, val_days=val_days, purge_days=1
    )
    grid_results: list[dict[str, Any]] = []

    for i, overrides in enumerate(TUNING_GRID, start=1):
        params = LGBMParams(n_estimators=n_estimators, **overrides)
        trainer = SignalClassifierTrainer(splitter=splitter, params=params)
        experiment = SignalClassifierExperiment(
            trainer=trainer,
            config=ExperimentConfig(
                run_name=f"tune_{i}_lr{overrides['learning_rate']}_nl{overrides['num_leaves']}",
                tags={"grid_search": "true", "min_profit_pct": str(min_profit_pct)},
            ),
        )
        run_id, result = experiment.run(df)
        mean_auc = result.summary()["mean_auc"]
        grid_results.append({"run_id": run_id, "mean_auc": mean_auc, **overrides})
        print(
            f"  [{i}/{len(TUNING_GRID)}] learning_rate={overrides['learning_rate']} "
            f"num_leaves={overrides['num_leaves']} -> mean_auc={mean_auc:.4f}"
        )

    best = max(grid_results, key=lambda r: r["mean_auc"])
    print()
    print(
        f"Best: learning_rate={best['learning_rate']} num_leaves={best['num_leaves']} "
        f"mean_auc={best['mean_auc']:.4f} (run_id={best['run_id']})"
    )


async def main() -> None:
    args = parse_args()
    setup_logging("development")
    set_correlation_id()

    if args.start >= args.end:
        raise SystemExit(
            f"--start {args.start.date()} must be before --end {args.end.date()}"
        )

    t0 = time.monotonic()

    logger.info(
        "loading_candles",
        symbols=len(args.symbols),
        start=args.start.date().isoformat(),
        end=args.end.date().isoformat(),
        interval=args.interval,
    )
    try:
        candles_by_symbol = await load_candles(
            args.symbols, args.start, args.end, args.interval
        )
    finally:
        await close_engine()

    if not candles_by_symbol:
        raise SystemExit("No candles loaded — check symbols and date range")

    total_candles = sum(len(df) for df in candles_by_symbol.values())
    logger.info(
        "candles_loaded",
        symbols=len(candles_by_symbol),
        candles=total_candles,
        elapsed_s=round(time.monotonic() - t0, 1),
    )

    t1 = time.monotonic()
    dataset = build_dataset(candles_by_symbol, min_profit_pct=args.min_profit_pct)
    logger.info(
        "dataset_built",
        signals=len(dataset),
        pos_rate=float(dataset["label"].mean()) if len(dataset) else 0.0,
        elapsed_s=round(time.monotonic() - t1, 1),
    )

    if dataset.empty:
        raise SystemExit("Dataset is empty — strategies produced no signals")

    t2 = time.monotonic()
    if args.tune:
        tune(
            dataset,
            train_days=args.train_days,
            val_days=args.val_days,
            n_estimators=args.n_estimators,
            min_profit_pct=args.min_profit_pct,
        )
    else:
        train(
            dataset,
            train_days=args.train_days,
            val_days=args.val_days,
            n_estimators=args.n_estimators,
            min_profit_pct=args.min_profit_pct,
        )
    logger.info("training_done", elapsed_s=round(time.monotonic() - t2, 1))
    logger.info("total_done", elapsed_s=round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
