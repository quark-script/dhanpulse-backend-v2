"""Tests for the NIFTY 50 seed helper."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.data_providers.dhan.security_map import NIFTY_50_STOCKS
from app.db.seeds.nifty50 import seed_nifty50


class TestSeedNifty50:
    @pytest.mark.asyncio
    async def test_returns_correct_counts(self) -> None:
        session = MagicMock()
        session.execute = AsyncMock()

        result = await seed_nifty50(session)

        assert result.stocks_upserted == len(NIFTY_50_STOCKS)
        assert result.indices_upserted == 3
        assert result.total == len(NIFTY_50_STOCKS) + 3

    @pytest.mark.asyncio
    async def test_executes_two_insert_statements(self) -> None:
        """One batch for stocks, one for indices."""
        session = MagicMock()
        session.execute = AsyncMock()

        await seed_nifty50(session)

        assert session.execute.call_count == 2

    @pytest.mark.asyncio
    async def test_rows_have_expected_shape(self) -> None:
        """Check that inserted rows carry dhan_security_id + correct is_index."""
        session = MagicMock()
        session.execute = AsyncMock()

        await seed_nifty50(session)

        # First call = stocks, second = indices
        stocks_stmt = session.execute.call_args_list[0].args[0]
        indices_stmt = session.execute.call_args_list[1].args[0]

        stock_rows = stocks_stmt.compile().params
        index_rows = indices_stmt.compile().params

        # Compiled params flatten positionally as symbol_m0, name_m0, is_index_m0, ...
        # Just assert we referenced the right columns.
        assert any("symbol" in k for k in stock_rows)
        assert any("dhan_security_id" in k for k in stock_rows)
        assert any("is_index" in k for k in stock_rows)
        assert any("symbol" in k for k in index_rows)
        assert any("dhan_security_id" in k for k in index_rows)

    @pytest.mark.asyncio
    async def test_does_not_commit(self) -> None:
        """Seed must leave commit to the caller."""
        session = MagicMock()
        session.execute = AsyncMock()
        session.commit = AsyncMock()

        await seed_nifty50(session)

        session.commit.assert_not_called()
