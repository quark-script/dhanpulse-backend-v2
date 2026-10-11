"""Overnight-gap intraday screen (FINDINGS pivot #2: event/overnight structure).

The intraday indicator catalog died because 5-minute price-action rules carry
~0 gross alpha (FINDINGS, 1.27M signals). Overnight gaps are a DIFFERENT
information source: news and global moves land while NSE is shut and are
priced in one shot at the 9:15 opening auction. If retail opening flow
over- or under-reacts, the open-to-close move after a gap is predictable:

- gap_fade   — trade AGAINST the gap at the open, square off at the close.
- gap_follow — trade WITH the gap at the open, square off at the close.

Both are intraday (MIS), so the intraday cost model applies and shorting is
allowed. Daily bars only: entry = day's open (the auction price — reachable
with a pre-open order), exit = day's close.

Measurement guards:
- Gap uses the PREVIOUS close of the same symbol; open->close is unaffected
  by splits/bonuses, but the gap is not — bhavcopy prices are unadjusted, so
  |gap| > max_gap_pct is dropped as a likely corporate action.
- Regime is the PRIOR trading day's (today's regime needs today's close).
- Optional point-in-time membership mask (survivorship-free universe).

KNOWN OPTIMISTIC BIASES — a pass is necessary, not sufficient:
1. Exit at the official close; MIS square-off happens ~15:15-15:20, and the
   NSE close is a last-30-minute VWAP. Slippage per side is charged to cover
   some of this, not all.
2. Full fill at the auction open for every name, every day.

Pure over DataFrames; no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from app.labels.cost_model import calculate_trade_cost

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import date

GAP_BUCKETS = [0.0, 1.0, 2.0, 4.0, np.inf]
GAP_LABELS = ["<1%", "1-2%", "2-4%", "4%+"]


@dataclass(frozen=True)
class GapConfig:
    min_gap_pct: float = 0.5
    max_gap_pct: float = 10.0  # beyond this: likely split/bonus/circuit
    position_value: float = 50_000.0
    slippage_pct_per_side: float = 0.02
    market_share: float = 0.5  # |nifty gap| >= share x |stock gap| -> "market"


def _cost_pct(price: float, position_value: float) -> float:
    qty = max(1, int(position_value // price))
    return calculate_trade_cost(price, qty).total_pct


def gap_trades(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    nifty_open: pd.Series,
    nifty_close: pd.Series,
    *,
    membership: pd.DataFrame | None = None,
    regime_by_date: Mapping[date, str] | None = None,
    config: GapConfig | None = None,
) -> pd.DataFrame:
    """One row per (symbol, day, strategy) for every qualifying gap.

    ``opens`` / ``closes`` are date x symbol panels on a shared DatetimeIndex
    of trading days; ``nifty_*`` are Series on (a superset of) that index.
    """
    cfg = config or GapConfig()
    idx = opens.index
    prev_close = closes.shift(1)
    gap = (opens / prev_close - 1) * 100
    intraday = (closes / opens - 1) * 100

    n_close = nifty_close.reindex(idx)
    n_gap = (nifty_open.reindex(idx) / n_close.shift(1) - 1) * 100

    ok = gap.abs().ge(cfg.min_gap_pct) & gap.abs().le(cfg.max_gap_pct)
    ok &= intraday.notna() & opens.gt(0)
    if membership is not None:
        ok &= (
            membership.reindex(index=idx, columns=opens.columns)
            .fillna(False)
            .astype(bool)
        )

    stacked = pd.DataFrame(
        {
            "gap_pct": gap.where(ok).stack(),
            "intraday_pct": intraday.where(ok).stack(),
            "open": opens.where(ok).stack(),
        }
    ).dropna()
    if stacked.empty:
        return pd.DataFrame()
    stacked.index.names = ["date", "symbol"]
    events = stacked.reset_index()
    events["nifty_gap_pct"] = n_gap.reindex(pd.DatetimeIndex(events["date"])).to_numpy()

    sign = np.sign(events["gap_pct"].to_numpy())
    same_dir = np.sign(events["nifty_gap_pct"].fillna(0).to_numpy()) == sign
    big_enough = (
        events["nifty_gap_pct"].abs().to_numpy()
        >= cfg.market_share * events["gap_pct"].abs().to_numpy()
    )
    events["gap_type"] = np.where(same_dir & big_enough, "market", "idiosyncratic")
    events["gap_dir"] = np.where(sign > 0, "up", "down")
    events["gap_bucket"] = pd.cut(
        events["gap_pct"].abs(), bins=GAP_BUCKETS, labels=GAP_LABELS
    ).astype(str)
    events["year"] = pd.DatetimeIndex(events["date"]).year

    if regime_by_date is not None:
        days = list(idx)
        prior = {
            days[i].date(): regime_by_date.get(days[i - 1].date())
            for i in range(1, len(days))
        }
        events["regime"] = [
            str(prior.get(d.date())) if prior.get(d.date()) is not None else "unknown"
            for d in pd.DatetimeIndex(events["date"])
        ]
    else:
        events["regime"] = "unknown"

    cost = np.array([_cost_pct(p, cfg.position_value) for p in events["open"]])
    friction = cost + 2 * cfg.slippage_pct_per_side

    fade = events.assign(
        strategy_id="gap_fade", gross_return_pct=-sign * events["intraday_pct"]
    )
    follow = events.assign(
        strategy_id="gap_follow", gross_return_pct=sign * events["intraday_pct"]
    )
    out = pd.concat([fade, follow], ignore_index=True)
    out["net_return_pct"] = out["gross_return_pct"] - np.concatenate(
        [friction, friction]
    )
    out["timestamp"] = pd.DatetimeIndex(out.pop("date"))
    return out


def return_decomposition(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    *,
    membership: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-year SUM of overnight (prev close->open) vs intraday (open->close)
    log returns for the equal-weighted universe — where does the money accrue?"""
    overnight = np.log(opens / closes.shift(1))
    intraday = np.log(closes / opens)
    if membership is not None:
        m = membership.reindex(index=opens.index, columns=opens.columns).fillna(False)
        overnight = overnight.where(m.astype(bool))
        intraday = intraday.where(m.astype(bool))
    years = pd.DatetimeIndex(opens.index).year
    ew_over = overnight.mean(axis=1) * 100
    ew_intra = intraday.mean(axis=1) * 100
    return pd.DataFrame(
        {
            "overnight_pct": ew_over.groupby(years).sum(),
            "intraday_pct": ew_intra.groupby(years).sum(),
        }
    ).round(2)


def year_consistency(trades: pd.DataFrame) -> float:
    """Share of calendar years in which the slice's mean net return is > 0."""
    if trades.empty:
        return 0.0
    by_year = trades.groupby(pd.DatetimeIndex(trades["timestamp"]).year)[
        "net_return_pct"
    ].mean()
    return float((by_year > 0).mean())
