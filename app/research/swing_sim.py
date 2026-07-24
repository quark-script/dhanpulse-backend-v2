"""Daily-bar swing trade simulator for the Edge Discovery Lab.

Execution semantics (the part most swing backtests cheat on):
- A signal computed on day t's close fills at day t+1's OPEN — never same-bar.
- Trailing stops are evaluated with data through t-1 and checked against day
  t's open/low: a gap through the stop fills at the actual open, not the
  stop price.
- Every trade is labeled with DELIVERY costs (calculate_delivery_cost), at a
  nominal POSITION_VALUE per position (sizing is out of scope; the nominal
  converts flat DP charges into percentage terms).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from app.indicators.atr import ATRIndicator
from app.labels.cost_model import calculate_delivery_cost

if TYPE_CHECKING:
    from app.strategies.swing.signals import SwingRules

POSITION_VALUE = 50_000.0


def _net_return_pct(gross_pct: float, entry_price: float) -> float:
    quantity = max(1, int(POSITION_VALUE // entry_price))
    cost = calculate_delivery_cost(entry_price, quantity)
    return round(gross_pct - cost.total_pct, 4)


def simulate_symbol(
    daily: pd.DataFrame,
    signals: pd.DataFrame,
    rules: SwingRules,
    symbol: str,
) -> list[dict]:
    """Run one symbol's daily frame through the entry/exit state machine."""
    n = len(daily)
    opens = daily["open"].to_numpy(dtype=float)
    lows = daily["low"].to_numpy(dtype=float)
    closes = daily["close"].to_numpy(dtype=float)
    stamps = pd.to_datetime(daily["timestamp"]).to_numpy()
    entry_sig = signals["entry"].to_numpy(dtype=bool)
    exit_sig = signals["exit_signal"].to_numpy(dtype=bool)
    # pandas-ta returns an empty/short series on warmup-sized frames;
    # reindex pads to frame length with NaN so positional access is safe.
    atr = (
        ATRIndicator()
        .compute(daily)
        .reindex(daily.index)
        .to_numpy(dtype=float)
    )

    trades: list[dict] = []
    entry_pending = False
    in_pos = False
    exit_pending = ""  # "" | "signal" | "time"
    entry_i = -1
    entry_price = 0.0
    highest_close = 0.0

    def close_trade(i: int, price: float, reason: str) -> None:
        nonlocal in_pos, exit_pending, entry_pending
        gross = (price - entry_price) / entry_price * 100
        trades.append(
            {
                "strategy_id": rules.strategy_id,
                "symbol": symbol,
                "direction": "long",
                "timestamp": stamps[entry_i],
                "exit_timestamp": stamps[i],
                "entry_price": round(entry_price, 4),
                "exit_price": round(price, 4),
                "holding_days": i - entry_i,
                "gross_return_pct": round(gross, 4),
                "net_return_pct": _net_return_pct(gross, entry_price),
                "exit_reason": reason,
                # atr == atr filters NaN (warmup bars)
                "atr_pct": round(atr[entry_i] / entry_price * 100, 4)
                if atr[entry_i] == atr[entry_i]
                else float("nan"),
            }
        )
        in_pos = False
        exit_pending = ""
        entry_pending = False

    for i in range(n):
        if in_pos:
            # 1) exits queued on yesterday's close fill at today's open
            if exit_pending:
                close_trade(i, opens[i], exit_pending)
            # 2) trailing stop vs today's open/low (trail uses data thru i-1)
            elif (
                rules.atr_trail_mult is not None
                and i > 0
                and atr[i - 1] == atr[i - 1]
            ):
                trail = highest_close - rules.atr_trail_mult * atr[i - 1]
                if opens[i] <= trail:
                    close_trade(i, opens[i], "trail_gap")
                elif lows[i] <= trail:
                    close_trade(i, trail, "trail")
            if in_pos:
                highest_close = max(highest_close, closes[i])
                # 3) end-of-day: queue exits for tomorrow's open
                if exit_sig[i]:
                    exit_pending = "signal"
                elif (
                    rules.time_stop_days is not None
                    and i - entry_i >= rules.time_stop_days
                ):
                    exit_pending = "time"
        elif entry_pending:
            entry_pending = False
            in_pos = True
            entry_i = i
            entry_price = opens[i]
            highest_close = closes[i]
            if exit_sig[i]:
                exit_pending = "signal"

        if not in_pos and not entry_pending and entry_sig[i]:
            entry_pending = True

    if in_pos:
        close_trade(n - 1, closes[n - 1], "end_of_data")

    return trades
