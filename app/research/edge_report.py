"""Rank edge pockets and flag decay for the Edge Discovery Lab.

Takes the enriched signal table, computes per-slice expectancy on the full
window *and* on a recent window, then flags each slice:

- ROBUST  — full-window lower-CI bound clears the cost floor AND the recent
            window is still positive (the edge survives), on enough trades.
- FRAGILE — positive over the full window but not on the recent window (decayed).
- DEAD    — not positive even on the full window.

The headline verdict decides the next project — see the design spec's decision
rule. Pure over a DataFrame; no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import pandas as pd

from app.research.expectancy import (
    BootstrapConfig,
    ExpectancyStats,
    compute_expectancy,
    slice_expectancy,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_EMPTY_STATS = compute_expectancy(pd.DataFrame({"net_return_pct": []}))


class EdgeFlag(StrEnum):
    ROBUST = "robust"
    FRAGILE = "fragile"
    DEAD = "dead"


class Verdict(StrEnum):
    ROBUST_POCKET_FOUND = "robust_pocket_found"
    ONLY_FRAGILE = "only_fragile"
    NONE = "none"


@dataclass(frozen=True)
class EdgeReportConfig:
    """Thresholds governing flags and the min-trades gate."""

    min_trades: int = 30
    recent_min_trades: int = 10
    cost_floor_pct: float = 0.0
    n_quantiles: int = 10
    bootstrap: BootstrapConfig | None = None


@dataclass(frozen=True)
class SliceEdge:
    """One pocket's full-window and recent-window edge, plus its flag."""

    dimension: str
    key: Any
    full: ExpectancyStats
    recent: ExpectancyStats
    flag: EdgeFlag


@dataclass(frozen=True)
class EdgeReport:
    slices: list[SliceEdge]
    verdict: Verdict


def _flag(
    full: ExpectancyStats, recent: ExpectancyStats, config: EdgeReportConfig
) -> EdgeFlag:
    floor = config.cost_floor_pct
    eligible = (
        full.n_trades >= config.min_trades
        and recent.n_trades >= config.recent_min_trades
    )
    robust = eligible and full.ci_low > floor and recent.mean_net_return_pct > floor
    if robust:
        return EdgeFlag.ROBUST
    if full.mean_net_return_pct > floor:
        return EdgeFlag.FRAGILE
    return EdgeFlag.DEAD


def _dimension_label(dim: str | Sequence[str]) -> str:
    return dim if isinstance(dim, str) else "+".join(dim)


def build_edge_report(
    rows: pd.DataFrame,
    *,
    recent_split_date: pd.Timestamp,
    dimensions: Sequence[str | Sequence[str]],
    config: EdgeReportConfig | None = None,
) -> EdgeReport:
    """Rank slices by lower-CI expectancy and flag decay across dimensions."""
    config = config or EdgeReportConfig()
    recent_rows = rows[pd.to_datetime(rows["timestamp"]) >= recent_split_date]

    edges: list[SliceEdge] = []
    for dim in dimensions:
        label = _dimension_label(dim)
        full_slices = slice_expectancy(
            rows, by=dim, n_quantiles=config.n_quantiles, bootstrap=config.bootstrap
        )
        recent_slices = slice_expectancy(
            recent_rows,
            by=dim,
            n_quantiles=config.n_quantiles,
            bootstrap=config.bootstrap,
        )
        for key, full in full_slices.items():
            recent = recent_slices.get(key, _EMPTY_STATS)
            edges.append(
                SliceEdge(
                    dimension=label,
                    key=key,
                    full=full,
                    recent=recent,
                    flag=_flag(full, recent, config),
                )
            )

    edges.sort(key=lambda e: e.full.ci_low, reverse=True)
    return EdgeReport(slices=edges, verdict=_verdict(edges))


def _verdict(edges: list[SliceEdge]) -> Verdict:
    flags = {e.flag for e in edges}
    if EdgeFlag.ROBUST in flags:
        return Verdict.ROBUST_POCKET_FOUND
    if EdgeFlag.FRAGILE in flags:
        return Verdict.ONLY_FRAGILE
    return Verdict.NONE
