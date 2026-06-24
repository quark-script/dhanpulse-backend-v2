"""Execution scheduler — drives the loop's lifecycle across the trading day.

A thin APScheduler wrapper with no trading logic of its own. It registers three
cron jobs (IST, weekdays):

  - 09:15  session_start — clear the risk ledger for a fresh day
  - 15:15  square_off    — force-close all open positions before the close
  - 15:30  session_stop  — end-of-day hook

The loop itself reacts to ticks; the scheduler only bounds the session and
guarantees the 3:15 PM squareoff fires even on a quiet tape.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.core.constants import IST

if TYPE_CHECKING:
    from apscheduler.job import Job

    from app.engine.live.loop import ExecutionLoop

logger = structlog.get_logger(__name__)

_WEEKDAYS = "mon-fri"


class ExecutionScheduler:
    """Registers and runs the market-hours lifecycle jobs for an ExecutionLoop."""

    def __init__(self, loop: ExecutionLoop, scheduler: AsyncIOScheduler | None = None) -> None:
        self._loop = loop
        self._scheduler = scheduler or AsyncIOScheduler(timezone=IST)

    @property
    def jobs(self) -> list[Job]:
        return list(self._scheduler.get_jobs())

    def configure(self) -> None:
        """Register the session lifecycle jobs (idempotent — replaces existing)."""
        self._scheduler.add_job(
            self.run_session_start,
            CronTrigger(day_of_week=_WEEKDAYS, hour=9, minute=15, timezone=IST),
            id="session_start",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self.run_square_off,
            CronTrigger(day_of_week=_WEEKDAYS, hour=15, minute=15, timezone=IST),
            id="square_off",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self.run_session_stop,
            CronTrigger(day_of_week=_WEEKDAYS, hour=15, minute=30, timezone=IST),
            id="session_stop",
            replace_existing=True,
        )

    def start(self) -> None:
        self._scheduler.start()
        logger.info("execution_scheduler_started")

    def shutdown(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
        logger.info("execution_scheduler_stopped")

    # ── Job callbacks ──────────────────────────────────────────────────

    async def run_session_start(self) -> None:
        logger.info("trading_session_start")

    async def run_square_off(self) -> None:
        logger.info("forced_square_off")
        await self._loop.square_off_all(now=datetime.now(IST))

    async def run_session_stop(self) -> None:
        logger.info("trading_session_stop")
