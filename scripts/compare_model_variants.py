"""CLI: compare LightGBM vs XGBoost vs CatBoost vs their ensemble (issue #28).

Trains each model type through the same walk-forward harness
(SignalClassifierTrainer, driven via model_factory) on the identical
dataset/splitter, then reports both ranking metrics (AUC, log loss,
Brier) and trading performance (compare_rule_vs_ml, filtered by
calibrated score) for each variant.

Example:
  uv run python scripts/compare_model_variants.py \
    --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK \
    --start 2024-04-22 --end 2026-04-20
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import pandas as pd
import structlog

if TYPE_CHECKING:
    from collections.abc import Callable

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
from app.ml.evaluation.comparison import compare_rule_vs_ml  # noqa: E402
from app.ml.models.catboost_classifier import CatBoostParams, SignalClassifierCatBoost  # noqa: E402
from app.ml.models.ensemble_classifier import EnsembleClassifier  # noqa: E402
from app.ml.models.lgbm_classifier import LGBMParams, SignalClassifier  # noqa: E402
from app.ml.models.xgb_classifier import SignalClassifierXGB, XGBParams  # noqa: E402
from app.ml.training.signal_classifier_trainer import (  # noqa: E402
    BinaryScorer,
    SignalClassifierTrainer,
    TrainingResult,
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
    parser.add_argument("--train-days", type=int, default=180)
    parser.add_argument("--val-days", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--min-profit-pct", type=float, default=0.0)
    parser.add_argument(
        "--thresholds",
        type=lambda s: tuple(float(x) for x in s.split(",")),
        default=(0.3, 0.4, 0.5, 0.6, 0.7),
        help="Calibrated score thresholds applied to every variant (default: 0.3,0.4,0.5,0.6,0.7)",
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


def _build_variants(
    n_estimators: int,
) -> dict[str, Callable[[], BinaryScorer]]:
    """Model factories, one per variant — each call must return a fresh,
    unfitted instance since the walk-forward harness calls it once per fold."""
    return {
        "lightgbm": lambda: SignalClassifier(params=LGBMParams(n_estimators=n_estimators)),
        "xgboost": lambda: SignalClassifierXGB(params=XGBParams(n_estimators=n_estimators)),
        "catboost": lambda: SignalClassifierCatBoost(
            params=CatBoostParams(n_estimators=n_estimators)
        ),
        "ensemble": lambda: EnsembleClassifier(
            models=[
                SignalClassifier(params=LGBMParams(n_estimators=n_estimators)),
                SignalClassifierXGB(params=XGBParams(n_estimators=n_estimators)),
                SignalClassifierCatBoost(params=CatBoostParams(n_estimators=n_estimators)),
            ],
            mode="average",
        ),
    }


def _print_summary_table(summaries: dict[str, dict[str, float]]) -> None:
    print()
    print("=" * 70)
    print("Walk-forward ranking metrics")
    print("=" * 70)
    print(f"  {'variant':<10} {'mean_auc':>9} {'mean_log_loss':>14} {'mean_brier':>11}")
    for name, summary in summaries.items():
        print(
            f"  {name:<10} {summary.get('mean_auc', float('nan')):>9.4f} "
            f"{summary.get('mean_log_loss', float('nan')):>14.4f} "
            f"{summary.get('mean_brier', float('nan')):>11.4f}"
        )
    print("=" * 70)


def _print_trading_table(df: pd.DataFrame, title: str) -> None:
    print()
    print("-" * 100)
    print(title)
    print("-" * 100)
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
    if dataset.empty:
        raise SystemExit("Dataset is empty — strategies produced no signals")
    logger.info("dataset_built", signals=len(dataset), elapsed_s=round(time.monotonic() - t0, 1))

    splitter = WalkForwardSplitter(train_days=args.train_days, val_days=args.val_days, purge_days=1)
    variants = _build_variants(args.n_estimators)

    summaries: dict[str, dict[str, float]] = {}
    results: dict[str, TrainingResult] = {}
    for name, factory in variants.items():
        t_variant = time.monotonic()
        trainer = SignalClassifierTrainer(splitter=splitter, model_factory=factory)
        result = trainer.train(dataset)
        results[name] = result
        summaries[name] = result.summary()
        logger.info(
            "variant_trained",
            variant=name,
            num_folds=len(result.folds),
            elapsed_s=round(time.monotonic() - t_variant, 1),
        )

    _print_summary_table(summaries)

    for name, result in results.items():
        report = compare_rule_vs_ml(
            result.oof_predictions, thresholds=args.thresholds, score_col="y_cal"
        )
        _print_trading_table(report, f"{name} — out-of-fold trading performance")

    logger.info("total_done", elapsed_s=round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
