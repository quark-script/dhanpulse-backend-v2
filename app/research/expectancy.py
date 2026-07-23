"""Pure expectancy statistics for the Edge Discovery Lab.

Given a meta-labeled signal table (one row per trade with a ``net_return_pct``
column), measure net-of-cost edge: win rate, mean return, expectancy in R units,
and a seeded bootstrap confidence interval on the mean so single lucky trades
cannot manufacture a phantom pocket.

No I/O, no DB — every function is a pure transform over a DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence

RETURN_COLUMN = "net_return_pct"
SCORE_COLUMN = "ml_score"
SCORE_QUANTILE_KEY = "ml_score_quantile"


@dataclass(frozen=True)
class BootstrapConfig:
    """Parameters for the bootstrap confidence interval on mean net return."""

    n_resamples: int = 1000
    confidence: float = 0.95
    seed: int = 42


@dataclass(frozen=True)
class ExpectancyStats:
    """Net-of-cost edge for a set of trades.

    Attributes:
        n_trades: Number of trades in the set.
        win_rate: Fraction with ``net_return_pct > 0``.
        mean_net_return_pct: Mean net return per trade, in percent.
        expectancy_r: Mean net return in units of average risk (R), where R is
            the average loss magnitude among losing trades. ``inf`` when there
            are winners but no losers; ``0.0`` when there is no edge to express.
        total_net_pnl_pct: Sum of per-trade net returns (equal-weighted), in
            percent.
        ci_low: Lower bound of the bootstrap CI on mean net return.
        ci_high: Upper bound of the bootstrap CI on mean net return.
    """

    n_trades: int
    win_rate: float
    mean_net_return_pct: float
    expectancy_r: float
    total_net_pnl_pct: float
    ci_low: float
    ci_high: float


_EMPTY = ExpectancyStats(
    n_trades=0,
    win_rate=0.0,
    mean_net_return_pct=0.0,
    expectancy_r=0.0,
    total_net_pnl_pct=0.0,
    ci_low=0.0,
    ci_high=0.0,
)


def _bootstrap_ci(
    returns: npt.NDArray[np.float64], config: BootstrapConfig
) -> tuple[float, float]:
    """Percentile bootstrap CI on the mean. Deterministic under the seed."""
    n = len(returns)
    if n <= 1:
        point = float(returns[0]) if n == 1 else 0.0
        return point, point
    rng = np.random.RandomState(config.seed)
    # Batch the resamples so the index matrix stays bounded (~50M cells);
    # a single (n_resamples, n) allocation is gigabytes for large slices.
    # Chunking by resample rows preserves the exact random stream, so
    # results are identical to the unbatched version under the same seed.
    batch = max(1, min(config.n_resamples, 50_000_000 // n))
    means_parts = []
    done = 0
    while done < config.n_resamples:
        take = min(batch, config.n_resamples - done)
        idx = rng.randint(0, n, size=(take, n))
        means_parts.append(returns[idx].mean(axis=1))
        done += take
    means = np.concatenate(means_parts)
    tail = (1.0 - config.confidence) / 2.0
    lo = float(np.percentile(means, tail * 100))
    hi = float(np.percentile(means, (1.0 - tail) * 100))
    return lo, hi


def compute_expectancy(
    rows: pd.DataFrame, *, bootstrap: BootstrapConfig | None = None
) -> ExpectancyStats:
    """Aggregate net-of-cost edge over a set of trades."""
    if rows.empty:
        return _EMPTY

    config = bootstrap or BootstrapConfig()
    returns = rows[RETURN_COLUMN].to_numpy(dtype=float)
    n = len(returns)

    win_rate = float((returns > 0).mean())
    mean_net = float(returns.mean())
    total = float(returns.sum())

    losers = returns[returns < 0]
    if len(losers) == 0:
        expectancy_r = float("inf") if mean_net > 0 else 0.0
    else:
        avg_loss = float(-losers.mean())  # positive magnitude
        expectancy_r = mean_net / avg_loss

    ci_low, ci_high = _bootstrap_ci(returns, config)

    return ExpectancyStats(
        n_trades=n,
        win_rate=win_rate,
        mean_net_return_pct=mean_net,
        expectancy_r=expectancy_r,
        total_net_pnl_pct=total,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def slice_expectancy(
    rows: pd.DataFrame,
    by: str | Sequence[str],
    *,
    n_quantiles: int = 10,
    bootstrap: BootstrapConfig | None = None,
) -> dict[Any, ExpectancyStats]:
    """Group trades by one or more dimensions and compute per-group stats.

    Dimensions are column names, except ``ml_score_quantile``, which is derived
    on the fly by bucketing the ``ml_score`` column into ``n_quantiles`` groups.

    Keys are the group value for a single dimension, or a tuple for several.
    """
    if rows.empty:
        return {}

    dims = [by] if isinstance(by, str) else list(by)
    working = rows
    group_keys: list[str] = []

    for dim in dims:
        if dim == SCORE_QUANTILE_KEY:
            working = working.copy()
            working[SCORE_QUANTILE_KEY] = pd.qcut(
                working[SCORE_COLUMN], q=n_quantiles, duplicates="drop"
            )
        group_keys.append(dim)

    grouped = working.groupby(group_keys, observed=True)
    result: dict[Any, ExpectancyStats] = {}
    for key, group in grouped:
        # pandas hands back a 1-tuple for a single grouping column; unwrap it.
        if len(group_keys) == 1 and isinstance(key, tuple):
            key = key[0]
        result[key] = compute_expectancy(group, bootstrap=bootstrap)
    return result
