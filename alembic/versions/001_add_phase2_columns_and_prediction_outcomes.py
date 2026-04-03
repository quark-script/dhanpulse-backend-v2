"""Add Phase 2 columns and prediction_outcomes table.

Adds to existing tables:
- stocks: dhan_security_id, nse_code
- candles: interval_minutes
- predictions: strategy_id, ml_score, ml_model_version, entry_price,
  stop_loss, target_price, feature_snapshot

Creates new table:
- prediction_outcomes: multi-horizon, cost-adjusted outcome tracking
  with MFE/MAE and target/stop analysis

Revision ID: 001
Revises: None
Create Date: 2026-04-03

"""
from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # -- stocks: add Dhan integration columns --
    op.add_column("stocks", sa.Column("dhan_security_id", sa.String(20)))
    op.add_column("stocks", sa.Column("nse_code", sa.String(20)))

    # -- candles: add interval support --
    op.add_column(
        "candles", sa.Column("interval_minutes", sa.Integer(), server_default="5")
    )

    # -- predictions: add strategy, ML, and feature columns --
    op.add_column("predictions", sa.Column("strategy_id", sa.String(50)))
    op.add_column("predictions", sa.Column("ml_score", sa.Float()))
    op.add_column("predictions", sa.Column("ml_model_version", sa.String(50)))
    op.add_column("predictions", sa.Column("entry_price", sa.Float()))
    op.add_column("predictions", sa.Column("stop_loss", sa.Float()))
    op.add_column("predictions", sa.Column("target_price", sa.Float()))
    op.add_column("predictions", sa.Column("feature_snapshot", JSONB()))

    # -- prediction_outcomes: new table --
    op.create_table(
        "prediction_outcomes",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("prediction_id", sa.String(), nullable=False, index=True),
        sa.Column("horizon_minutes", sa.Integer(), nullable=False),
        # Raw returns
        sa.Column("return_pct", sa.Float(), nullable=False),
        sa.Column("actual_direction", sa.String(10), nullable=False),
        # Cost-adjusted returns
        sa.Column("net_return_pct", sa.Float(), nullable=False),
        sa.Column("round_trip_cost_pct", sa.Float(), nullable=False),
        # Path-dependent metrics
        sa.Column("mfe_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("mae_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("time_to_mfe_minutes", sa.Integer()),
        # Target/stop analysis
        sa.Column("hit_target_1r", sa.Boolean(), server_default="false"),
        sa.Column("hit_target_1_5r", sa.Boolean(), server_default="false"),
        sa.Column("hit_target_2r", sa.Boolean(), server_default="false"),
        # Timestamp
        sa.Column(
            "checked_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )

    # Index for efficient lookups
    op.create_index(
        "ix_prediction_outcomes_pred_horizon",
        "prediction_outcomes",
        ["prediction_id", "horizon_minutes"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_table("prediction_outcomes")

    op.drop_column("predictions", "feature_snapshot")
    op.drop_column("predictions", "target_price")
    op.drop_column("predictions", "stop_loss")
    op.drop_column("predictions", "entry_price")
    op.drop_column("predictions", "ml_model_version")
    op.drop_column("predictions", "ml_score")
    op.drop_column("predictions", "strategy_id")

    op.drop_column("candles", "interval_minutes")

    op.drop_column("stocks", "nse_code")
    op.drop_column("stocks", "dhan_security_id")
