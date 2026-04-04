"""Thin MLflow wrapper for experiment tracking."""

from __future__ import annotations

from typing import Any

import mlflow

from app.core.config import settings


def init_tracking(uri: str | None = None) -> None:
    """Initialize MLflow tracking URI."""
    mlflow.set_tracking_uri(uri or settings.mlflow_tracking_uri)


def log_experiment(
    experiment_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
) -> str:
    """Log a single experiment run. Returns run_id."""
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)
        return run.info.run_id


def log_model(run_id: str, model: Any, model_name: str) -> None:
    """Log a trained model artifact to an existing run."""
    with mlflow.start_run(run_id=run_id):
        mlflow.sklearn.log_model(model, model_name)
