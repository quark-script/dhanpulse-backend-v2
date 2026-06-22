"""Add paper_trades table.

Creates a dedicated, user-agnostic table for completed paper-trading trades
emitted by the PaperBroker (Phase 8). Purely additive — touches no existing
table — and fully reversible.

Revision ID: 002
Revises: 001
Create Date: 2026-06-22

"""
from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "002"
down_revision: str | None = "001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "paper_trades",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("side", sa.String(10), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("exit_price", sa.Float()),
        sa.Column("pnl", sa.Float()),
        sa.Column("pnl_pct", sa.Float()),
        sa.Column("strategy_id", sa.String(50)),
        sa.Column("opened_at", sa.DateTime(timezone=True)),
        sa.Column("closed_at", sa.DateTime(timezone=True)),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_paper_trades_run_id", "paper_trades", ["run_id"])
    op.create_index("ix_paper_trades_symbol", "paper_trades", ["symbol"])


def downgrade() -> None:
    op.drop_index("ix_paper_trades_symbol", table_name="paper_trades")
    op.drop_index("ix_paper_trades_run_id", table_name="paper_trades")
    op.drop_table("paper_trades")
