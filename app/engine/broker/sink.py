"""DB-backed TradeSink — persists closed paper trades to the paper_trades table.

Implements the TradeSink protocol (``record``). Each completed Trade from the
PaperBroker is written through a PaperTradeRepository, tagged with the run_id of
the current paper-trading session so #36's validation can read a run back.

The caller owns the AsyncSession lifecycle and commits; the sink only stages
rows via the repository (which flushes), matching the repo-layer convention.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.db.repositories.paper_trade import PaperTradeRepository
    from app.domain.portfolio import Trade


class DBTradeSink:
    """TradeSink that writes closed trades to the paper_trades table."""

    def __init__(self, repository: PaperTradeRepository, run_id: str) -> None:
        self._repo = repository
        self._run_id = run_id

    async def record(self, trade: Trade) -> None:
        await self._repo.create(
            run_id=self._run_id,
            symbol=trade.symbol,
            side=str(trade.side),
            quantity=trade.quantity,
            entry_price=trade.entry_price,
            exit_price=trade.exit_price,
            pnl=trade.pnl,
            pnl_pct=trade.pnl_pct,
            strategy_id=trade.strategy_id,
            opened_at=trade.opened_at,
            closed_at=trade.closed_at,
        )
