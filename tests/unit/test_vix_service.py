"""Tests for VIX service."""

from datetime import datetime, timedelta

import pytest

from app.core.constants import IST
from app.domain.enums import VIXLevel
from app.services.vix import (
    VIXService,
    classify_vix,
    vix_position_scale,
)


class TestClassifyVix:
    def test_low(self) -> None:
        assert classify_vix(10.0) == VIXLevel.LOW
        assert classify_vix(12.9) == VIXLevel.LOW

    def test_normal(self) -> None:
        assert classify_vix(13.0) == VIXLevel.NORMAL
        assert classify_vix(15.5) == VIXLevel.NORMAL
        assert classify_vix(19.9) == VIXLevel.NORMAL

    def test_high(self) -> None:
        assert classify_vix(20.0) == VIXLevel.HIGH
        assert classify_vix(24.9) == VIXLevel.HIGH

    def test_extreme(self) -> None:
        assert classify_vix(25.0) == VIXLevel.EXTREME
        assert classify_vix(40.0) == VIXLevel.EXTREME

    def test_boundary_low_normal(self) -> None:
        assert classify_vix(12.99) == VIXLevel.LOW
        assert classify_vix(13.0) == VIXLevel.NORMAL

    def test_boundary_normal_high(self) -> None:
        assert classify_vix(19.99) == VIXLevel.NORMAL
        assert classify_vix(20.0) == VIXLevel.HIGH


class TestVixPositionScale:
    def test_low_full_size(self) -> None:
        assert vix_position_scale(VIXLevel.LOW) == 1.0

    def test_normal_reduced(self) -> None:
        assert vix_position_scale(VIXLevel.NORMAL) == 0.8

    def test_high_half(self) -> None:
        assert vix_position_scale(VIXLevel.HIGH) == 0.5

    def test_extreme_minimal(self) -> None:
        assert vix_position_scale(VIXLevel.EXTREME) == 0.2


class TestVIXService:
    def _make_service(self) -> VIXService:
        from unittest.mock import AsyncMock

        provider = AsyncMock()
        return VIXService(provider=provider)

    def test_initial_state(self) -> None:
        svc = self._make_service()
        assert svc.current_vix is None
        assert svc.current_level is None

    def test_get_regime_default(self) -> None:
        svc = self._make_service()
        # No data → defaults to NORMAL
        assert svc.get_regime() == VIXLevel.NORMAL

    def test_get_regime_explicit(self) -> None:
        svc = self._make_service()
        assert svc.get_regime(30.0) == VIXLevel.EXTREME
        assert svc.get_regime(10.0) == VIXLevel.LOW

    def test_should_reduce_exposure_default(self) -> None:
        svc = self._make_service()
        # Default NORMAL → no reduction
        assert svc.should_reduce_exposure() is False

    def test_should_reduce_high(self) -> None:
        svc = self._make_service()
        svc._last_level = VIXLevel.HIGH
        assert svc.should_reduce_exposure() is True

    def test_should_reduce_extreme(self) -> None:
        svc = self._make_service()
        svc._last_level = VIXLevel.EXTREME
        assert svc.should_reduce_exposure() is True

    def test_is_stale_no_data(self) -> None:
        svc = self._make_service()
        assert svc.is_stale() is True

    def test_is_stale_recent(self) -> None:
        svc = self._make_service()
        svc._last_updated = datetime.now(IST)
        assert svc.is_stale() is False

    def test_is_stale_old(self) -> None:
        svc = self._make_service()
        svc._last_updated = datetime.now(IST) - timedelta(minutes=15)
        assert svc.is_stale(max_age_minutes=10) is True

    @pytest.mark.asyncio
    async def test_fetch_current_vix(self) -> None:
        from unittest.mock import AsyncMock

        provider = AsyncMock()
        provider.fetch_ltp.return_value = {"INDIA VIX": 18.5}
        svc = VIXService(provider=provider)

        result = await svc.fetch_current_vix()

        assert result == 18.5
        assert svc.current_vix == 18.5
        assert svc.current_level == VIXLevel.NORMAL
        assert svc._last_updated is not None

    @pytest.mark.asyncio
    async def test_fetch_vix_zero(self) -> None:
        from unittest.mock import AsyncMock

        provider = AsyncMock()
        provider.fetch_ltp.return_value = {}
        svc = VIXService(provider=provider)

        result = await svc.fetch_current_vix()

        assert result == 0.0
        assert svc.current_vix is None  # Not updated on zero
