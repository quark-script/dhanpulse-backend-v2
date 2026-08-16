"""Monthly-rebalanced cross-sectional momentum portfolio.

Ranks the universe by trailing return (skipping the most recent stretch to dodge
short-term reversal), holds the top N equal-weight, rebalances at each month-end,
and marks to market daily so the equity curve and drawdown are honest. Selection
made on a rebalance day earns returns only from the NEXT day (no look-ahead).

Momentum is the classic higher-return factor and a TREND edge — it complements
the mean-reversion pieces and is the natural 'higher-return satellite' on top of
the regime core. Survivorship caveat: measured on today's index members, so raw
returns are optimistic; apply a haircut before trusting the magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.research.regime_overlay import (
    annualized_sharpe,
    cagr_pct,
    max_drawdown_pct,
)


@dataclass(frozen=True)
class MomentumResult:
    final_equity: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe: float
    avg_holdings: float
    annual_turnover: float
    equity_dates: npt.NDArray[np.datetime64] = field(
        default_factory=lambda: np.array([], dtype="datetime64[ns]")
    )
    equity_curve: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.array([], dtype=float)
    )


def explode_membership_snapshots(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Explode niftyhistory-style membership snapshots into tidy rows.

    ``snapshots`` has one row per index reconstitution with an ``effective_date``
    and a comma-joined ``symbols`` string listing the full membership on/after
    that date. Returns tidy ``(effective_date, symbol)`` rows (dates parsed to
    datetime), the input :func:`build_membership_mask` expects. Whitespace around
    each symbol is trimmed; internal spaces (e.g. ``"ARE& M"``) are preserved.
    """
    out = snapshots[["effective_date", "symbols"]].copy()
    out["effective_date"] = pd.to_datetime(out["effective_date"])
    out["symbol"] = out["symbols"].str.split(",")
    out = out.explode("symbol")
    # Canonicalize to the NSE ticker form: no whitespace (the CSV has stray
    # spaces like "ARE& M"; NSE trades it as "ARE&M"). Bhavcopy symbols have no
    # spaces, so this keeps the membership keys matchable end-to-end.
    out["symbol"] = out["symbol"].str.replace(r"\s+", "", regex=True)
    out = out[out["symbol"] != ""]
    return out[["effective_date", "symbol"]].reset_index(drop=True)


def build_membership_mask(
    effective_rows: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """Turn point-in-time index-membership snapshots into a per-day boolean mask.

    ``effective_rows`` is tidy ``(effective_date, symbol)`` data: for each index
    reconstitution ``effective_date``, one row per member symbol on/after that
    date (the format the niftyhistory.in constituent CSVs expand to). The full
    membership is carried forward until the next ``effective_date`` — so a name
    dropped at a later reconstitution simply stops appearing, and one added later
    is absent until its date. Dates before the first snapshot have no members.

    Returns a boolean frame indexed by ``dates`` with one column per symbol
    (restricted to ``symbols`` when given, so names that were never members still
    appear as all-False columns).
    """
    rows = effective_rows.copy()
    rows["effective_date"] = pd.to_datetime(rows["effective_date"])
    snapshots = (
        rows.assign(_member=True)
        .pivot_table(
            index="effective_date",
            columns="symbol",
            values="_member",
            aggfunc="first",
        )
        .sort_index()
    )

    # Align on tz-naive timestamps for the forward-fill, then restore the caller's
    # (possibly tz-aware) index on the result.
    target = pd.DatetimeIndex(dates)
    naive_target = target.tz_localize(None) if target.tz is not None else target
    snapshots.index = pd.DatetimeIndex(snapshots.index)

    mask = snapshots.reindex(naive_target, method="ffill")
    mask.index = target
    if symbols is not None:
        mask = mask.reindex(columns=symbols)
    # snapshots hold True / NaN (object); .eq(True) yields a clean boolean frame
    # (False for NaN) without the fillna-downcast FutureWarning.
    return mask.eq(True)


def simulate_momentum_portfolio(
    prices: pd.DataFrame,
    *,
    lookback: int = 252,
    skip: int = 21,
    top_n: int = 20,
    cost_bps: float = 26.0,
    membership: pd.DataFrame | None = None,
) -> MomentumResult:
    """Backtest a monthly-rebalanced top-N momentum portfolio.

    ``prices`` is a date-indexed frame of daily closes, one column per symbol.
    Momentum = price[t-skip] / price[t-lookback] - 1. On each month-end the top
    ``top_n`` names by momentum are selected equal-weight; they earn returns from
    the following day. Turnover at each rebalance is charged ``cost_bps``.

    ``membership`` is an optional boolean point-in-time index-membership mask
    (see :func:`build_membership_mask`). When given, only names that were index
    members as of each rebalance day are eligible for selection — this removes
    the survivorship-bias inflation of ranking today's index on old data. When
    ``None``, the full column universe is eligible (survivorship-biased).
    """
    prices = prices.sort_index()
    idx = prices.index
    n = len(idx)
    if n < 2:
        return MomentumResult(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    rets = prices.pct_change(fill_method=None)
    momentum = prices.shift(skip) / prices.shift(lookback) - 1.0

    # Align the point-in-time membership mask to the price grid once, so each
    # rebalance day can be filtered to names that were index members that day.
    if membership is not None:
        membership = (
            membership.reindex(index=prices.index, method="ffill")
            .reindex(columns=prices.columns)
            .eq(True)
        )

    # Month labels only mark rebalance boundaries; drop tz first (period is
    # tz-naive and the tz is uniform anyway).
    naive = idx.tz_localize(None) if idx.tz is not None else idx
    period = naive.to_period("M")
    is_rebalance = np.append(period[:-1].to_numpy() != period[1:].to_numpy(), True)

    cost = cost_bps / 10_000.0
    holdings: list[str] = []
    prev_holdings: list[str] = []
    port_ret = np.zeros(n)
    holding_counts: list[int] = []
    turnover_total = 0.0

    for i in range(n):
        # Return for day i is earned by YESTERDAY's holdings (no look-ahead).
        if i > 0 and prev_holdings:
            day_ret = rets.iloc[i][prev_holdings].mean()
            port_ret[i] = 0.0 if pd.isna(day_ret) else float(day_ret)

        if is_rebalance[i]:
            mom_row = momentum.iloc[i].dropna()
            if membership is not None:
                eligible = membership.iloc[i]
                mom_row = mom_row[
                    eligible.reindex(mom_row.index).fillna(False).to_numpy()
                ]
            new_holdings = (
                mom_row.nlargest(top_n).index.tolist()
                if len(mom_row) >= top_n
                else []
            )
            if new_holdings or holdings:
                changed = len(set(new_holdings) ^ set(holdings))
                denom = max(len(new_holdings), len(holdings), 1)
                turn = changed / denom
                turnover_total += turn
                port_ret[i] -= turn * cost
            holdings = new_holdings

        prev_holdings = holdings
        holding_counts.append(len(holdings))

    equity: npt.NDArray[np.float64] = np.cumprod(1.0 + port_ret).astype(np.float64)
    years = (idx[-1] - idx[0]).days / 365.25

    return MomentumResult(
        final_equity=float(equity[-1]),
        cagr_pct=cagr_pct(equity, years),
        max_drawdown_pct=max_drawdown_pct(equity),
        sharpe=annualized_sharpe(port_ret),
        avg_holdings=float(np.mean(holding_counts)) if holding_counts else 0.0,
        annual_turnover=turnover_total / years if years > 0 else 0.0,
        equity_dates=idx.to_numpy(),
        equity_curve=equity,
    )
