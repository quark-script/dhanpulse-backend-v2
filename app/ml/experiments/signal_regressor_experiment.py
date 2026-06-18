"""MLflow-backed experiment runner for the signal return regressor.

Wraps SignalRegressorTrainer to log params, per-fold metrics, aggregate
metrics, feature importance artifacts, and the final model — mirrors
signal_classifier_experiment.py with regression-appropriate metrics.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
import pandas as pd

from app.ml.tracking import init_tracking

if TYPE_CHECKING:
    from app.ml.training.signal_regressor_trainer import (
        RegressorTrainingResult,
        SignalRegressorTrainer,
    )


@dataclass
class RegressorExperimentConfig:
    """MLflow experiment configuration."""

    experiment_name: str = "signal_regressor"
    run_name: str | None = None
    tracking_uri: str | None = None
    tags: dict[str, str] | None = None


class SignalRegressorExperiment:
    """Orchestrates regressor training + MLflow logging."""

    def __init__(
        self,
        trainer: SignalRegressorTrainer,
        config: RegressorExperimentConfig | None = None,
    ) -> None:
        self._trainer = trainer
        self._config = config or RegressorExperimentConfig()

    def run(self, dataset: pd.DataFrame) -> tuple[str, RegressorTrainingResult]:
        """Train, log to MLflow, and return (run_id, RegressorTrainingResult)."""
        init_tracking(self._config.tracking_uri)
        mlflow.set_experiment(self._config.experiment_name)

        with mlflow.start_run(run_name=self._config.run_name) as run:
            if self._config.tags:
                mlflow.set_tags(self._config.tags)

            mlflow.log_params(self._trainer._params.to_dict())
            mlflow.log_param("num_rows", len(dataset))
            mlflow.log_param(
                "mean_net_return_pct",
                float(dataset["net_return_pct"].mean()) if len(dataset) else 0.0,
            )

            result = self._trainer.train(dataset)

            for fold in result.folds:
                for key, value in fold.to_metrics().items():
                    mlflow.log_metric(f"fold_{fold.fold}_{key}", value)

            for key, value in result.summary().items():
                mlflow.log_metric(key, value)

            self._log_artifacts(result)

            return run.info.run_id, result

    def _log_artifacts(self, result: RegressorTrainingResult) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            oof_path = tmp_path / "oof_predictions.parquet"
            result.oof_predictions.to_parquet(oof_path, index=False)
            mlflow.log_artifact(str(oof_path))

            imp_path = tmp_path / "feature_importance.csv"
            imp_df = pd.DataFrame(
                {
                    "mean_gain": result.feature_importance_mean,
                    "std_gain": result.feature_importance_std,
                }
            )
            imp_df.to_csv(imp_path)
            mlflow.log_artifact(str(imp_path))

            if result.permutation_importance is not None:
                perm_path = tmp_path / "permutation_importance.csv"
                result.permutation_importance.to_csv(perm_path)
                mlflow.log_artifact(str(perm_path))

            summary_path = tmp_path / "summary.json"
            summary_path.write_text(json.dumps(result.summary(), indent=2))
            mlflow.log_artifact(str(summary_path))

            if result.final_model is not None:
                model_path = tmp_path / "signal_regressor.joblib"
                result.final_model.save(model_path)
                mlflow.log_artifact(str(model_path))
