"""Shared feature-column selection for walk-forward trainers.

strategy_id and direction are kept as categorical features (not excluded
as metadata) so models can learn strategy-specific feature interactions
instead of treating every strategy's signals identically.
"""

from __future__ import annotations

import pandas as pd

CATEGORICAL_COLUMNS = ("strategy_id", "direction")


def select_feature_columns(
    df: pd.DataFrame, meta_columns: tuple[str, ...], target_column: str
) -> list[str]:
    """Categorical signal context plus numeric columns, excluding metadata."""
    exclude = (set(meta_columns) | {target_column}) - set(CATEGORICAL_COLUMNS)
    categorical = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    numeric = [
        c
        for c in df.columns
        if c not in exclude and c not in categorical and pd.api.types.is_numeric_dtype(df[c])
    ]
    return categorical + numeric
