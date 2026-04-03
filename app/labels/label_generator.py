"""Multi-horizon, cost-adjusted label generator.

Generates labels from candle data for both:
1. Live outcome tracking (after a prediction is made)
2. Batch label generation for ML training datasets

Labels produced per signal:
- return_pct: raw % return at horizon
- net_return_pct: return after round-trip costs
- mfe_pct: Max Favorable Excursion (best move in signal direction)
- mae_pct: Max Adverse Excursion (worst move against signal direction)
- time_to_mfe_minutes: how quickly the best move was reached
- hit_target_1r/1.5r/2r: did MFE reach target before MAE hit stop?
- actual_direction: UP/DOWN/FLAT after costs (min 0.10% move)
"""

import pandas as pd

from app.domain.cost import CostBreakdown
from app.domain.enums import ActualDirection
from app.labels.cost_model import CostModelConfig, calculate_trade_cost

# Horizons to track (minutes)
HORIZONS = [5, 10, 15, 30, 60]

# Minimum move after costs to be considered directional
MIN_MOVE_PCT = 0.10


class LabelResult:
    """Labels computed for a single signal at a single horizon."""

    __slots__ = (
        "actual_direction",
        "hit_target_1_5r",
        "hit_target_1r",
        "hit_target_2r",
        "horizon_minutes",
        "mae_pct",
        "mfe_pct",
        "net_return_pct",
        "return_pct",
        "round_trip_cost_pct",
        "time_to_mfe_minutes",
    )

    def __init__(self) -> None:
        self.horizon_minutes: int = 0
        self.return_pct: float = 0.0
        self.net_return_pct: float = 0.0
        self.round_trip_cost_pct: float = 0.0
        self.actual_direction: ActualDirection = ActualDirection.FLAT
        self.mfe_pct: float = 0.0
        self.mae_pct: float = 0.0
        self.time_to_mfe_minutes: int | None = None
        self.hit_target_1r: bool = False
        self.hit_target_1_5r: bool = False
        self.hit_target_2r: bool = False

    def to_dict(self) -> dict:
        return {
            "horizon_minutes": self.horizon_minutes,
            "return_pct": self.return_pct,
            "net_return_pct": self.net_return_pct,
            "round_trip_cost_pct": self.round_trip_cost_pct,
            "actual_direction": self.actual_direction.value,
            "mfe_pct": self.mfe_pct,
            "mae_pct": self.mae_pct,
            "time_to_mfe_minutes": self.time_to_mfe_minutes,
            "hit_target_1r": self.hit_target_1r,
            "hit_target_1_5r": self.hit_target_1_5r,
            "hit_target_2r": self.hit_target_2r,
        }


def compute_labels_for_signal(
    signal_price: float,
    signal_direction: str,
    candles_after: pd.DataFrame,
    interval_minutes: int = 5,
    quantity: int = 100,
    cost_config: CostModelConfig | None = None,
    stop_loss_pct: float | None = None,
) -> list[LabelResult]:
    """Compute multi-horizon labels for a single signal.

    Args:
        signal_price: entry price at signal time
        signal_direction: 'LONG' or 'SHORT'
        candles_after: DataFrame with columns [timestamp, open, high, low, close, volume]
                       ordered chronologically, starting AFTER signal candle
        interval_minutes: candle interval (default 5)
        quantity: shares for cost calculation (default 100)
        cost_config: cost model params (uses defaults if None)
        stop_loss_pct: optional stop loss as % of entry (for target/stop analysis).
                       If None, uses the opening range or ATR-based default.

    Returns:
        List of LabelResult, one per horizon that has enough candle data.
    """
    if candles_after.empty or signal_price <= 0:
        return []

    is_long = signal_direction == "LONG"

    # Compute round-trip cost once
    cost: CostBreakdown = calculate_trade_cost(signal_price, quantity, cost_config)

    results: list[LabelResult] = []

    for horizon in HORIZONS:
        candles_needed = horizon // interval_minutes
        if candles_needed < 1 or len(candles_after) < candles_needed:
            continue

        horizon_candles = candles_after.iloc[:candles_needed]
        result = _compute_single_horizon(
            signal_price=signal_price,
            is_long=is_long,
            horizon_candles=horizon_candles,
            horizon_minutes=horizon,
            interval_minutes=interval_minutes,
            cost=cost,
            stop_loss_pct=stop_loss_pct,
        )
        results.append(result)

    return results


def _compute_single_horizon(
    signal_price: float,
    is_long: bool,
    horizon_candles: pd.DataFrame,
    horizon_minutes: int,
    interval_minutes: int,
    cost: CostBreakdown,
    stop_loss_pct: float | None,
) -> LabelResult:
    """Compute labels for one signal at one horizon."""
    result = LabelResult()
    result.horizon_minutes = horizon_minutes
    result.round_trip_cost_pct = cost.total_pct

    # -- Return at horizon --
    exit_price = float(horizon_candles.iloc[-1]["close"])
    if is_long:
        result.return_pct = round((exit_price - signal_price) / signal_price * 100, 4)
    else:
        result.return_pct = round((signal_price - exit_price) / signal_price * 100, 4)

    result.net_return_pct = round(result.return_pct - cost.total_pct, 4)

    # -- Actual direction (cost-adjusted) --
    if result.net_return_pct >= MIN_MOVE_PCT:
        result.actual_direction = ActualDirection.UP
    elif result.net_return_pct <= -MIN_MOVE_PCT:
        result.actual_direction = ActualDirection.DOWN
    else:
        result.actual_direction = ActualDirection.FLAT

    # -- MFE / MAE from candle path --
    highs = horizon_candles["high"].values
    lows = horizon_candles["low"].values

    if is_long:
        # MFE = best upward move, MAE = worst downward move
        best_price = float(max(highs))
        worst_price = float(min(lows))
        result.mfe_pct = round((best_price - signal_price) / signal_price * 100, 4)
        result.mae_pct = round((signal_price - worst_price) / signal_price * 100, 4)
    else:
        # MFE = best downward move, MAE = worst upward move
        best_price = float(min(lows))
        worst_price = float(max(highs))
        result.mfe_pct = round((signal_price - best_price) / signal_price * 100, 4)
        result.mae_pct = round((worst_price - signal_price) / signal_price * 100, 4)

    # Ensure non-negative (MFE/MAE are magnitudes)
    result.mfe_pct = max(result.mfe_pct, 0.0)
    result.mae_pct = max(result.mae_pct, 0.0)

    # -- Time to MFE --
    result.time_to_mfe_minutes = _find_time_to_mfe(
        horizon_candles, signal_price, is_long, interval_minutes
    )

    # -- Target/stop analysis --
    if stop_loss_pct is not None and stop_loss_pct > 0:
        risk = stop_loss_pct
        result.hit_target_1r = result.mfe_pct >= risk and not _stop_hit_first(
            horizon_candles, signal_price, is_long, risk, risk
        )
        result.hit_target_1_5r = result.mfe_pct >= risk * 1.5 and not _stop_hit_first(
            horizon_candles, signal_price, is_long, risk, risk * 1.5
        )
        result.hit_target_2r = result.mfe_pct >= risk * 2.0 and not _stop_hit_first(
            horizon_candles, signal_price, is_long, risk, risk * 2.0
        )

    return result


def _find_time_to_mfe(
    candles: pd.DataFrame,
    signal_price: float,
    is_long: bool,
    interval_minutes: int,
) -> int | None:
    """Find how many minutes until the max favorable excursion was reached."""
    best_val = 0.0
    best_idx = 0

    for i, (_, row) in enumerate(candles.iterrows()):
        if is_long:
            excursion = (float(row["high"]) - signal_price) / signal_price * 100
        else:
            excursion = (signal_price - float(row["low"])) / signal_price * 100

        if excursion > best_val:
            best_val = excursion
            best_idx = i

    if best_val <= 0:
        return None

    return (best_idx + 1) * interval_minutes


def _stop_hit_first(
    candles: pd.DataFrame,
    signal_price: float,
    is_long: bool,
    stop_pct: float,
    target_pct: float,
) -> bool:
    """Check if stop loss was hit before target on a candle-by-candle basis.

    Returns True if stop was hit first (trade lost), False if target hit first.
    """
    stop_price = (
        signal_price * (1 - stop_pct / 100)
        if is_long
        else signal_price * (1 + stop_pct / 100)
    )
    target_price = (
        signal_price * (1 + target_pct / 100)
        if is_long
        else signal_price * (1 - target_pct / 100)
    )

    for _, row in candles.iterrows():
        low = float(row["low"])
        high = float(row["high"])

        if is_long:
            if low <= stop_price:
                return True
            if high >= target_price:
                return False
        else:
            if high >= stop_price:
                return True
            if low <= target_price:
                return False

    # Neither hit within horizon
    return False
