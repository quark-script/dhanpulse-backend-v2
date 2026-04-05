"""Tests for historical backfill service."""

from datetime import datetime, timedelta

from app.core.constants import DHAN_MAX_HISTORY_DAYS, IST
from app.services.backfill import BackfillProgress, BackfillResult, BackfillService


class TestBackfillProgress:
    def test_initial_state(self) -> None:
        p = BackfillProgress(symbol="RELIANCE")
        assert p.symbol == "RELIANCE"
        assert p.total_chunks == 0
        assert p.completed_chunks == 0
        assert p.candles_fetched == 0
        assert p.candles_stored == 0
        assert p.errors == []

    def test_is_complete(self) -> None:
        p = BackfillProgress(symbol="TCS", total_chunks=3, completed_chunks=3)
        assert p.is_complete is True

    def test_is_not_complete(self) -> None:
        p = BackfillProgress(symbol="TCS", total_chunks=3, completed_chunks=1)
        assert p.is_complete is False

    def test_pct_complete(self) -> None:
        p = BackfillProgress(symbol="TCS", total_chunks=4, completed_chunks=2)
        assert p.pct_complete == 50.0

    def test_pct_complete_zero_chunks(self) -> None:
        p = BackfillProgress(symbol="TCS", total_chunks=0)
        assert p.pct_complete == 100.0


class TestBackfillResult:
    def test_initial_state(self) -> None:
        r = BackfillResult()
        assert r.symbols_requested == 0
        assert r.symbols_completed == 0
        assert r.total_candles_fetched == 0
        assert r.errors == []
        assert r.progress == {}


class TestBackfillService:
    def _make_service(self):
        from unittest.mock import AsyncMock, MagicMock

        provider = AsyncMock()
        session = MagicMock()
        svc = BackfillService(provider=provider, session=session)
        return svc, provider, session

    def test_compute_chunks_short_range(self) -> None:
        svc, _, _ = self._make_service()
        chunks = svc._compute_chunks(
            datetime(2026, 1, 1, tzinfo=IST),
            datetime(2026, 2, 1, tzinfo=IST),
        )
        assert len(chunks) == 1  # 31 days < 90 days

    def test_compute_chunks_exact_90(self) -> None:
        svc, _, _ = self._make_service()
        start = datetime(2026, 1, 1, tzinfo=IST)
        end = start + timedelta(days=DHAN_MAX_HISTORY_DAYS)
        chunks = svc._compute_chunks(start, end)
        assert len(chunks) == 1

    def test_compute_chunks_180_days(self) -> None:
        svc, _, _ = self._make_service()
        start = datetime(2026, 1, 1, tzinfo=IST)
        end = start + timedelta(days=180)
        chunks = svc._compute_chunks(start, end)
        assert len(chunks) == 2

    def test_compute_chunks_270_days(self) -> None:
        svc, _, _ = self._make_service()
        start = datetime(2025, 1, 1, tzinfo=IST)
        end = start + timedelta(days=270)
        chunks = svc._compute_chunks(start, end)
        assert len(chunks) == 3

    def test_compute_chunks_empty_range(self) -> None:
        svc, _, _ = self._make_service()
        dt = datetime(2026, 1, 1, tzinfo=IST)
        chunks = svc._compute_chunks(dt, dt)
        assert len(chunks) == 0

    def test_chunk_boundaries_no_overlap(self) -> None:
        svc, _, _ = self._make_service()
        start = datetime(2025, 1, 1, tzinfo=IST)
        end = start + timedelta(days=200)
        chunks = svc._compute_chunks(start, end)

        for i in range(len(chunks) - 1):
            _, chunk_end = chunks[i]
            next_start, _ = chunks[i + 1]
            # Next chunk starts after current ends
            assert next_start > chunk_end
