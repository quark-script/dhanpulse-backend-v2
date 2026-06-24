"""Tests for the ExecutionScheduler — market-hours lifecycle for the loop."""

from app.engine.live.scheduler import ExecutionScheduler


class _LoopDouble:
    def __init__(self) -> None:
        self.squared_off = False

    async def square_off_all(self, *, now) -> None:
        self.squared_off = True


class TestScheduling:
    def test_configure_registers_session_lifecycle_jobs(self):
        sched = ExecutionScheduler(_LoopDouble())
        sched.configure()
        ids = {job.id for job in sched.jobs}
        assert {"session_start", "square_off", "session_stop"} <= ids

    def test_square_off_job_fires_at_3_15(self):
        sched = ExecutionScheduler(_LoopDouble())
        sched.configure()
        job = next(j for j in sched.jobs if j.id == "square_off")
        trigger = str(job.trigger)
        assert "hour='15'" in trigger
        assert "minute='15'" in trigger

    def test_jobs_run_only_on_weekdays(self):
        sched = ExecutionScheduler(_LoopDouble())
        sched.configure()
        job = next(j for j in sched.jobs if j.id == "session_start")
        assert "mon-fri" in str(job.trigger)

    async def test_square_off_callback_invokes_loop(self):
        loop = _LoopDouble()
        sched = ExecutionScheduler(loop)
        await sched.run_square_off()
        assert loop.squared_off is True
