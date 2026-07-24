"""Portfolio-level backtester for swing trades.

Per-trade expectancy is capacity-blind: when more signals fire than you can
hold, you take a subset. This walks a trade table chronologically under a
capital + concurrent-position cap and an equal-weight sizing rule, producing a
realistic equity curve, CAGR, and max drawdown — the numbers that decide
whether an edge is actually deployable, not just positive on paper.

Event-driven: each trade is an (enter, exit) pair. At entry a free slot is
funded with equity/max_positions; at exit the position (with its net return)
returns to cash. One position per symbol at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd


@dataclass(frozen=True)
class PortfolioResult:
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    n_taken: int
    n_skipped: int
    # Daily equity curve (forward-filled from event-level equity), so the
    # satellite can be blended with the daily core in core_satellite.py.
    equity_dates: npt.NDArray[np.datetime64] = field(
        default_factory=lambda: np.array([], dtype="datetime64[ns]")
    )
    equity_curve: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.array([], dtype=float)
    )


def simulate_portfolio(
    trades: pd.DataFrame,
    *,
    initial_capital: float = 1_000_000.0,
    max_positions: int = 10,
) -> PortfolioResult:
    """Walk trades under a capital + concurrent-position cap.

    trades needs columns: symbol, timestamp (entry), exit_timestamp,
    net_return_pct. Entries fill at ``timestamp``; a slot is funded with
    equity/max_positions and freed at ``exit_timestamp`` with its net return
    applied. Skips a signal when all slots are full or the symbol is already
    held.
    """
    if trades.empty:
        return PortfolioResult(
            initial_capital=initial_capital,
            final_equity=initial_capital,
            total_return_pct=0.0,
            cagr_pct=0.0,
            max_drawdown_pct=0.0,
            n_taken=0,
            n_skipped=0,
        )

    # Build a chronological event stream. Exits are processed before entries
    # on the same timestamp so a slot freed today can be refilled today.
    events: list[tuple[pd.Timestamp, int, int]] = []
    for i, row in enumerate(trades.itertuples(index=False)):
        events.append((row.timestamp, 1, i))  # 1 = enter (sorts after exit)
        events.append((row.exit_timestamp, 0, i))  # 0 = exit
    events.sort(key=lambda e: (e[0], e[1]))

    net = trades["net_return_pct"].to_numpy(dtype=float)
    symbols = trades["symbol"].to_numpy()

    cash = initial_capital
    open_cost: dict[int, float] = {}  # trade index -> size at cost
    held_symbols: set[object] = set()
    n_taken = 0
    n_skipped = 0
    peak = initial_capital
    max_dd = 0.0

    def equity() -> float:
        return cash + sum(open_cost.values())

    event_ts: list[pd.Timestamp] = []
    event_eq: list[float] = []
    for ts, kind, idx in events:
        if kind == 0:  # exit
            if idx in open_cost:
                size = open_cost.pop(idx)
                cash += size * (1.0 + net[idx] / 100.0)
                held_symbols.discard(symbols[idx])
        else:  # enter
            sym = symbols[idx]
            if len(open_cost) >= max_positions or sym in held_symbols:
                n_skipped += 1
                continue
            size = min(equity() / max_positions, cash)
            if size <= 0:
                n_skipped += 1
                continue
            open_cost[idx] = size
            cash -= size
            held_symbols.add(sym)
            n_taken += 1

        eq = equity()
        peak = max(peak, eq)
        if peak > 0:
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)
        event_ts.append(ts)
        event_eq.append(eq)

    # Daily equity curve: last equity per calendar day, forward-filled.
    pts = pd.Series(event_eq, index=pd.to_datetime(event_ts))
    pts = pts[~pts.index.duplicated(keep="last")].sort_index()
    daily = pts.resample("1D").last().ffill()
    equity_dates = daily.index.to_numpy()
    equity_curve = daily.to_numpy(dtype=float)

    final = equity()
    entry_ts = pd.to_datetime(trades["timestamp"])
    exit_ts = pd.to_datetime(trades["exit_timestamp"])
    years = (exit_ts.max() - entry_ts.min()).days / 365.25
    cagr = (
        ((final / initial_capital) ** (1.0 / years) - 1.0) * 100.0
        if years > 0 and final > 0
        else 0.0
    )

    return PortfolioResult(
        initial_capital=initial_capital,
        final_equity=final,
        total_return_pct=(final / initial_capital - 1.0) * 100.0,
        cagr_pct=cagr,
        max_drawdown_pct=max_dd,
        n_taken=n_taken,
        n_skipped=n_skipped,
        equity_dates=equity_dates,
        equity_curve=equity_curve,
    )
