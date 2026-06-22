"""Alembic async migration environment."""

import asyncio
from logging.config import fileConfig

from sqlalchemy.ext.asyncio import create_async_engine

from alembic import context
from app.core.config import settings
from app.db.models.alert import AlertHistoryModel, PriceAlertModel  # noqa: F401

# Import all models so Alembic can detect them
from app.db.models.base import Base
from app.db.models.candle import CandleModel  # noqa: F401
from app.db.models.daily_analytics import DailyAnalyticsModel  # noqa: F401
from app.db.models.outcome import OutcomeModel  # noqa: F401
from app.db.models.paper_trade import PaperTradeModel  # noqa: F401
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

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode — generates SQL script."""
    url = settings.database_url or config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:  # type: ignore[no-untyped-def]
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run migrations in 'online' mode with async engine."""
    url = settings.database_url
    if not url:
        raise RuntimeError("DATABASE_URL not configured for migrations")

    engine = create_async_engine(url)
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


def run_migrations_online() -> None:
    """Entry point for online migrations."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
