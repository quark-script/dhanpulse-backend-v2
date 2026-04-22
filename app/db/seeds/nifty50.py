"""Seed the stocks table with NIFTY 50 constituents + key indices.

Populates each row's `dhan_security_id` from `app/data_providers/dhan/security_map.py`
so `BackfillService` can resolve symbols to Dhan instruments.

Idempotent: re-running updates dhan_security_id/is_index/name on existing
rows (matched by unique `symbol`) without touching unrelated columns like
yahoo_symbol or sector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.dialects.postgresql import insert

from app.data_providers.dhan.security_map import (
    BANK_NIFTY,
    INDIA_VIX,
    NIFTY_50,
    NIFTY_50_STOCKS,
    SecurityInfo,
)
from app.db.models.stock import StockModel

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass
class SeedResult:
    stocks_upserted: int
    indices_upserted: int

    @property
    def total(self) -> int:
        return self.stocks_upserted + self.indices_upserted


def _row(info: SecurityInfo, *, is_index: bool) -> dict[str, object]:
    return {
        "symbol": info.symbol,
        "name": info.name or info.symbol,
        "is_index": is_index,
        "is_active": True,
        "dhan_security_id": info.security_id,
    }


async def seed_nifty50(session: AsyncSession) -> SeedResult:
    """Upsert the 50 NIFTY constituents + 3 indices into `stocks`.

    Caller is responsible for committing the session.
    """
    stock_rows = [_row(info, is_index=False) for info in NIFTY_50_STOCKS.values()]
    index_rows = [
        _row(NIFTY_50, is_index=True),
        _row(BANK_NIFTY, is_index=True),
        _row(INDIA_VIX, is_index=True),
    ]

    for rows in (stock_rows, index_rows):
        if not rows:
            continue
        stmt = insert(StockModel).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol"],
            set_={
                "dhan_security_id": stmt.excluded.dhan_security_id,
                "is_index": stmt.excluded.is_index,
                "name": stmt.excluded.name,
            },
        )
        await session.execute(stmt)

    return SeedResult(
        stocks_upserted=len(stock_rows),
        indices_upserted=len(index_rows),
    )
