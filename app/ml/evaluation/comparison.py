"""Rule-only vs ML-filtered performance comparison (issue #29).

Takes the out-of-fold predictions from SignalClassifierTrainer.train() —
which already carry trade economics (net_return_pct) alongside the
calibrated score — and compares "take every signal" against "take only
signals above a score threshold" at several thresholds, reusing the
existing PerformanceEvaluator (Sharpe/Sortino/drawdown/etc.) so results
line up with the rest of the backtesting reports.
"""

from __future__ import annotations

import pandas as pd

from app.ml.evaluation.evaluator import PerformanceEvaluator, PerformanceReport


def compare_rule_vs_ml(
    oof_predictions: pd.DataFrame,
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7),
    score_col: str = "y_cal",
) -> pd.DataFrame:
    """Compare rule-only (all signals) vs ML-filtered (score >= threshold).

    oof_predictions must come from TrainingResult.oof_predictions, which
    carries net_return_pct per out-of-fold signal.
    """
    evaluator = PerformanceEvaluator()
    reports: dict[str, PerformanceReport] = {
        "rule_only": evaluator.evaluate(oof_predictions["net_return_pct"])
    }
    for t in thresholds:
        subset = oof_predictions[oof_predictions[score_col] >= t]
        reports[f"ml_filtered (score>={t})"] = evaluator.evaluate(
            subset["net_return_pct"]
        )
    return evaluator.compare(reports)


def compare_by_strategy(
    oof_predictions: pd.DataFrame,
    threshold: float = 0.5,
    score_col: str = "y_cal",
) -> pd.DataFrame:
    """Per-strategy breakdown of rule-only vs ML-filtered at one threshold."""
    evaluator = PerformanceEvaluator()
    out_rows = []
    for strategy_id, group in oof_predictions.groupby("strategy_id"):
        filtered_group = group[group[score_col] >= threshold]
        for label, returns in (
            ("rule_only", group["net_return_pct"]),
            (f"ml_filtered (>={threshold})", filtered_group["net_return_pct"]),
        ):
            report = evaluator.evaluate(returns)
            out_rows.append({"strategy_id": strategy_id, "variant": label, **report.to_dict()})
    return pd.DataFrame(out_rows)
