"""Initialize a fresh local database from ORM models.

The existing Alembic migration (001) only ALTERs tables assumed to exist
from the original Supabase schema. For a fresh local docker Postgres, we
create all tables from SQLAlchemy models and then stamp the migration as
applied so future migrations run cleanly.

Run: uv run python scripts/init_db.py
"""

from __future__ import annotations

import asyncio
import subprocess

from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import settings
from app.db.models.alert import AlertHistoryModel, PriceAlertModel  # noqa: F401
from app.db.models.base import Base
from app.db.models.candle import CandleModel  # noqa: F401
from app.db.models.daily_analytics import DailyAnalyticsModel  # noqa: F401
from app.db.models.outcome import OutcomeModel  # noqa: F401
from app.db.models.portfolio import (  # noqa: F401
    RealPositionModel,
    VirtualPortfolioModel,
    VirtualPositionModel,
)
from app.db.models.prediction import PredictionModel  # noqa: F401
from app.db.models.prediction_outcome import PredictionOutcomeModel  # noqa: F401
from app.db.models.stock import StockModel  # noqa: F401
from app.db.models.trade_journal import TradeJournalModel  # noqa: F401
from app.db.models.user import UserProfileModel  # noqa: F401
from app.db.models.watchlist import WatchlistItemModel, WatchlistModel  # noqa: F401


async def create_schema() -> None:
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set")

    engine = create_async_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


def stamp_alembic_head() -> None:
    result = subprocess.run(
        ["uv", "run", "alembic", "stamp", "head"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"alembic stamp failed:\n{result.stderr}")
    print(result.stdout.strip())


async def main() -> None:
    print("Creating schema from ORM models...")
    await create_schema()
    print("Stamping alembic migration head...")
    stamp_alembic_head()
    print("Done. DB is ready.")


if __name__ == "__main__":
    asyncio.run(main())
