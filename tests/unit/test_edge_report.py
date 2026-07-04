"""Tests for edge-report ranking + decay flagging (Edge Discovery Lab, #47).

The report splits each slice into a full-window and a recent-window stat, flags
ROBUST / FRAGILE / DEAD, and emits a headline verdict that decides the next
project. A min-trades gate stops thin slices from ever being called ROBUST.
"""

import numpy as np
import pandas as pd

from app.research.edge_report import (
    EdgeFlag,
    EdgeReport,
    EdgeReportConfig,
    Verdict,
    build_edge_report,
)

_SPLIT = pd.Timestamp("2025-05-15")
_DATES = pd.date_range("2025-01-01", "2025-06-30", freq="4D")[:40]


def _regime_rows(regime: str, fn) -> pd.DataFrame:
    """Build 40 trades for a regime; fn(date) -> net_return_pct."""
    return pd.DataFrame(
        {
            "timestamp": _DATES,
            "net_return_pct": [fn(d) for d in _DATES],
            "regime": regime,
        }
    )


def _mixed_universe() -> pd.DataFrame:
    bull = _regime_rows("bull", lambda d: 0.5)  # always positive -> ROBUST
    chop = _regime_rows(  # positive early, negative recent -> FRAGILE
        "chop", lambda d: 0.4 if d < _SPLIT else -0.4
    )
    bear = _regime_rows("bear", lambda d: -0.5)  # always negative -> DEAD
    return pd.concat([bull, chop, bear], ignore_index=True)


def _cfg(**kw) -> EdgeReportConfig:
    base = {"min_trades": 20, "recent_min_trades": 3, "cost_floor_pct": 0.0}
    base.update(kw)
    return EdgeReportConfig(**base)


class TestFlagging:
    def test_consistently_positive_slice_is_robust(self):
        report = build_edge_report(
            _mixed_universe(),
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        flags = {s.key: s.flag for s in report.slices}
        assert flags["bull"] == EdgeFlag.ROBUST

    def test_positive_full_but_negative_recent_is_fragile(self):
        report = build_edge_report(
            _mixed_universe(),
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        flags = {s.key: s.flag for s in report.slices}
        assert flags["chop"] == EdgeFlag.FRAGILE

    def test_negative_slice_is_dead(self):
        report = build_edge_report(
            _mixed_universe(),
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        flags = {s.key: s.flag for s in report.slices}
        assert flags["bear"] == EdgeFlag.DEAD


class TestMinTradesGate:
    def test_thin_positive_slice_never_robust(self):
        # Only 5 trades, all positive — real edge unknowable, must not be ROBUST.
        thin = _regime_rows("bull", lambda d: 0.5).iloc[:5]
        report = build_edge_report(
            thin,
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(min_trades=20),
        )
        assert report.slices[0].flag != EdgeFlag.ROBUST


class TestRanking:
    def test_slices_sorted_by_lower_ci_descending(self):
        report = build_edge_report(
            _mixed_universe(),
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        ci_lows = [s.full.ci_low for s in report.slices]
        assert ci_lows == sorted(ci_lows, reverse=True)
        assert report.slices[0].key == "bull"


class TestVerdict:
    def test_robust_pocket_found(self):
        report = build_edge_report(
            _mixed_universe(),
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        assert report.verdict == Verdict.ROBUST_POCKET_FOUND

    def test_only_fragile(self):
        chop = _regime_rows("chop", lambda d: 0.4 if d < _SPLIT else -0.4)
        report = build_edge_report(
            chop,
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        assert report.verdict == Verdict.ONLY_FRAGILE

    def test_none_when_all_dead(self):
        bear = _regime_rows("bear", lambda d: -0.5)
        report = build_edge_report(
            bear,
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        assert report.verdict == Verdict.NONE


class TestMultiDimension:
    def test_combined_dimension_label(self):
        rows = _mixed_universe()
        rows["direction"] = np.where(rows.index % 2 == 0, "long", "short")
        report = build_edge_report(
            rows,
            recent_split_date=_SPLIT,
            dimensions=[["regime", "direction"]],
            config=_cfg(min_trades=5),
        )
        assert any(s.dimension == "regime+direction" for s in report.slices)
        assert any(isinstance(s.key, tuple) for s in report.slices)


class TestReportShape:
    def test_report_is_edge_report(self):
        report = build_edge_report(
            _mixed_universe(),
            recent_split_date=_SPLIT,
            dimensions=["regime"],
            config=_cfg(),
        )
        assert isinstance(report, EdgeReport)
        assert len(report.slices) == 3
