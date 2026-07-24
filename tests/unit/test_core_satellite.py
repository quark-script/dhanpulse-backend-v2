"""Tests for the core-satellite blender.

Combines two daily equity curves (core = regime-scaled index, satellite = the
edge portfolio) at a fixed weight, daily-rebalanced, and reports blended
metrics on their overlapping dates.
"""

import numpy as np
import pandas as pd
import pytest

from app.research.core_satellite import BlendResult, blend_core_satellite


def _curve(vals, start="2024-01-01"):
    dates = pd.date_range(start, periods=len(vals), freq="D").to_numpy()
    return dates, np.asarray(vals, dtype=float)


class TestBlend:
    def test_all_core_weight_tracks_core(self):
        cd, ce = _curve([100, 110, 121])
        sd, se = _curve([100, 100, 100])  # flat satellite
        r = blend_core_satellite(cd, ce, sd, se, core_weight=1.0)
        # 100% core -> blended growth equals the core's growth multiple (1.21x).
        assert r.final_equity == pytest.approx(1.21, abs=1e-6)

    def test_blend_is_weighted_average_of_daily_returns(self):
        # core +10%/day, satellite 0%/day, 50/50 -> ~+5%/day blended.
        cd, ce = _curve([100, 110, 121])
        sd, se = _curve([100, 100, 100])
        r = blend_core_satellite(cd, ce, sd, se, core_weight=0.5)
        # two +5% days -> 1.05^2
        assert r.final_equity == pytest.approx(1.05**2, abs=1e-6)

    def test_only_overlapping_dates_used(self):
        cd, ce = _curve([100, 110, 121, 133], start="2024-01-01")
        sd, se = _curve([100, 100, 100], start="2024-01-02")  # starts a day later
        r = blend_core_satellite(cd, ce, sd, se, core_weight=1.0)
        # overlap is 3 days (Jan 2-4) -> 2 return steps
        assert r.n_days == 3

    def test_returns_result_type(self):
        cd, ce = _curve([100, 101, 102])
        sd, se = _curve([100, 101, 102])
        r = blend_core_satellite(cd, ce, sd, se, core_weight=0.8)
        assert isinstance(r, BlendResult)
        assert r.max_drawdown_pct >= 0.0


