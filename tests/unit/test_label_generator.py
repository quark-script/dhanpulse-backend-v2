"""Tests for the multi-horizon label generator."""

from datetime import datetime, timedelta

import pandas as pd

from app.domain.enums import ActualDirection
from app.labels.label_generator import compute_labels_for_signal


def _make_candles(
    prices: list[tuple[float, float, float, float]],
    start: datetime | None = None,
    interval_minutes: int = 5,
) -> pd.DataFrame:
    """Helper: create candle DataFrame from (open, high, low, close) tuples."""
    start = start or datetime(2026, 4, 3, 9, 20)
    rows = []
    for i, (o, h, low, c) in enumerate(prices):
        rows.append(
            {
                "timestamp": start + timedelta(minutes=i * interval_minutes),
                "open": o,
                "high": h,
                "low": low,
                "close": c,
                "volume": 10000,
            }
        )
    return pd.DataFrame(rows)


class TestComputeLabels:
    def test_basic_long_profitable(self):
        """LONG signal where price moves up — should show positive return."""
        signal_price = 100.0
        # 12 candles = 60 min of data → all 5 horizons
        candles = _make_candles(
            [(100, 101, 99.5, 100.5)] * 12
        )
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        assert len(labels) == 5  # 5, 10, 15, 30, 60

        # All should have positive raw return (close=100.5, entry=100)
        for label in labels:
            assert label.return_pct == 0.5

    def test_basic_short_profitable(self):
        """SHORT signal where price drops — should show positive return."""
        signal_price = 100.0
        candles = _make_candles([(100, 100.5, 98.5, 99.0)] * 12)
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="SHORT",
            candles_after=candles,
        )
        # SHORT profit = (entry - exit) / entry * 100 = (100 - 99) / 100 = 1.0%
        assert labels[0].return_pct == 1.0

    def test_mfe_mae_long(self):
        """MFE/MAE for LONG: MFE from highs, MAE from lows."""
        signal_price = 100.0
        candles = _make_candles([
            (100, 102, 99, 101),  # high=102, low=99
        ])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        assert len(labels) == 1  # only 5-min horizon
        assert labels[0].mfe_pct == 2.0  # (102-100)/100 * 100
        assert labels[0].mae_pct == 1.0  # (100-99)/100 * 100

    def test_mfe_mae_short(self):
        """MFE/MAE for SHORT: MFE from lows, MAE from highs."""
        signal_price = 100.0
        candles = _make_candles([
            (100, 103, 97, 99),
        ])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="SHORT",
            candles_after=candles,
        )
        assert labels[0].mfe_pct == 3.0  # (100-97)/100 * 100
        assert labels[0].mae_pct == 3.0  # (103-100)/100 * 100

    def test_cost_adjusted_direction_flat(self):
        """Tiny move below cost floor → FLAT direction."""
        signal_price = 1000.0
        # close at 1000.5 = 0.05% move, below 0.10% threshold
        candles = _make_candles([(1000, 1001, 999.5, 1000.5)])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        assert labels[0].actual_direction == ActualDirection.FLAT

    def test_cost_adjusted_direction_up(self):
        """Large enough move after costs → UP direction."""
        signal_price = 1000.0
        # close at 1005 = 0.5% move, well above costs
        candles = _make_candles([(1000, 1006, 999, 1005)])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        assert labels[0].actual_direction == ActualDirection.UP

    def test_net_return_deducts_costs(self):
        """Net return should be strictly less than raw return."""
        signal_price = 2000.0
        candles = _make_candles([(2000, 2020, 1990, 2010)] * 12)
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        for label in labels:
            assert label.net_return_pct < label.return_pct
            assert label.round_trip_cost_pct > 0

    def test_time_to_mfe(self):
        """Time to MFE should point to the candle with best excursion."""
        signal_price = 100.0
        candles = _make_candles([
            (100, 101, 99.5, 100.5),  # candle 1: high=101
            (100.5, 103, 100, 102),   # candle 2: high=103 ← MFE
        ])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        # 5-min horizon uses only candle 1 → MFE at candle 1 = 5 min
        assert labels[0].time_to_mfe_minutes == 5
        # 10-min horizon uses both candles → MFE at candle 2 = 10 min
        assert labels[1].time_to_mfe_minutes == 10

    def test_target_stop_analysis(self):
        """With stop_loss_pct, target/stop flags should be set."""
        signal_price = 100.0
        candles = _make_candles([
            (100, 102, 99.5, 101.5),  # MFE = 2%, no stop hit (low=99.5 > 99)
        ])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
            stop_loss_pct=1.0,  # 1% stop = Rs 99
        )
        # MFE = 2% >= 1R (1%), target hit first
        assert labels[0].hit_target_1r is True
        # MFE = 2% >= 1.5R (1.5%), target hit first
        assert labels[0].hit_target_1_5r is True
        # MFE = 2% >= 2R (2.0%), exactly at boundary
        assert labels[0].hit_target_2r is True

    def test_stop_hit_before_target(self):
        """Stop hit first → target flags should be False."""
        signal_price = 100.0
        candles = _make_candles([
            (100, 100.5, 98, 99),  # low=98 hits 1% stop before 1% target
        ])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
            stop_loss_pct=1.0,
        )
        assert labels[0].hit_target_1r is False

    def test_insufficient_candles(self):
        """Not enough candles → no labels for that horizon."""
        signal_price = 100.0
        candles = _make_candles([(100, 101, 99, 100.5)])  # only 1 candle = 5 min
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        assert len(labels) == 1
        assert labels[0].horizon_minutes == 5

    def test_empty_candles(self):
        """Empty candle data → no labels."""
        labels = compute_labels_for_signal(
            signal_price=100.0,
            signal_direction="LONG",
            candles_after=pd.DataFrame(),
        )
        assert labels == []

    def test_zero_price(self):
        """Zero signal price → no labels."""
        candles = _make_candles([(100, 101, 99, 100)])
        labels = compute_labels_for_signal(
            signal_price=0.0,
            signal_direction="LONG",
            candles_after=candles,
        )
        assert labels == []

    def test_label_to_dict(self):
        """LabelResult.to_dict() should return all fields."""
        signal_price = 100.0
        candles = _make_candles([(100, 102, 99, 101)])
        labels = compute_labels_for_signal(
            signal_price=signal_price,
            signal_direction="LONG",
            candles_after=candles,
        )
        d = labels[0].to_dict()
        assert "horizon_minutes" in d
        assert "return_pct" in d
        assert "net_return_pct" in d
        assert "mfe_pct" in d
        assert "mae_pct" in d
        assert "actual_direction" in d
        assert d["actual_direction"] in ("UP", "DOWN", "FLAT")
