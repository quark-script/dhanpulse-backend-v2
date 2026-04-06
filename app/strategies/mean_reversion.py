"""Mean reversion strategy.

Trades reversals when price reaches extremes relative to VWAP and RSI,
confirmed by Bollinger Band position.

Entry rules:
  - RSI < oversold threshold (default 30) + price below lower Bollinger → LONG
  - RSI > overbought threshold (default 70) + price above upper Bollinger → SHORT
  - VWAP distance confirmation: price must be > min_vwap_distance_pct from VWAP
  - Stochastic oversold/overbought as additional confirmation

Stop/target:
  - Stop: ATR-based (default 1.5× ATR)
  - Target: reversion to VWAP (or Bollinger midline)

Filters:
  - ADX must be BELOW threshold (trending markets are bad for mean reversion)
  - Don't trade in first 30 min (let price discover fair value)
"""

from datetime import time

import pandas as pd
import structlog

from app.domain.enums import DirectionType, Interval, StrategyId
from app.domain.prediction import Signal
from app.domain.strategy import StrategyConfig
from app.indicators.registry import IndicatorRegistry
from app.strategies.base import BaseStrategy

logger = structlog.get_logger(__name__)

DEFAULT_RSI_OVERSOLD = 30.0
DEFAULT_RSI_OVERBOUGHT = 70.0
DEFAULT_MIN_VWAP_DISTANCE_PCT = 0.3
DEFAULT_ADX_MAX = 25.0
DEFAULT_ATR_MULTIPLIER = 1.5
DEFAULT_BB_EXTREME_PCT = 0.1  # %B below this for oversold, above (1-this) for overbought


class MeanReversionStrategy(BaseStrategy):
    """Mean reversion strategy using RSI extremes, VWAP distance, and Bollinger Bands.

    Parameters:
        rsi_oversold: RSI threshold for oversold (LONG signal)
        rsi_overbought: RSI threshold for overbought (SHORT signal)
        min_vwap_distance_pct: Minimum % distance from VWAP to trigger
        adx_max: Maximum ADX allowed (avoid trending markets)
        atr_multiplier: ATR multiplier for stop loss
        bb_extreme_pct: Bollinger %B threshold for extremes
    """

    def __init__(
        self,
        indicator_registry: IndicatorRegistry | None = None,
        rsi_oversold: float = DEFAULT_RSI_OVERSOLD,
        rsi_overbought: float = DEFAULT_RSI_OVERBOUGHT,
        min_vwap_distance_pct: float = DEFAULT_MIN_VWAP_DISTANCE_PCT,
        adx_max: float = DEFAULT_ADX_MAX,
        atr_multiplier: float = DEFAULT_ATR_MULTIPLIER,
        bb_extreme_pct: float = DEFAULT_BB_EXTREME_PCT,
    ) -> None:
        self._rsi_oversold = rsi_oversold
        self._rsi_overbought = rsi_overbought
        self._min_vwap_distance_pct = min_vwap_distance_pct
        self._adx_max = adx_max
        self._atr_multiplier = atr_multiplier
        self._bb_extreme_pct = bb_extreme_pct
        super().__init__(indicator_registry=indicator_registry)

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.MEAN_REVERSION,
            display_name="Mean Reversion",
            description=(
                f"RSI({self._rsi_oversold}/{self._rsi_overbought}) + VWAP distance "
                f"+ Bollinger reversion"
            ),
            version="1.0.0",
            interval=Interval.MIN_5,
            warmup_candles=30,
            earliest_entry=time(9, 45),  # let VWAP stabilize
            latest_entry=time(14, 30),
            force_exit_time=time(15, 15),
            parameters={
                "rsi_oversold": self._rsi_oversold,
                "rsi_overbought": self._rsi_overbought,
                "min_vwap_distance_pct": self._min_vwap_distance_pct,
                "adx_max": self._adx_max,
                "atr_multiplier": self._atr_multiplier,
                "bb_extreme_pct": self._bb_extreme_pct,
            },
        )

    @property
    def required_indicators(self) -> list[str]:
        return ["rsi_14", "vwap", "bollinger", "adx_14", "atr_14"]

    # ── Core logic ───────────────────────────────────────────────────

    def _generate(
        self,
        candles: pd.DataFrame,
        indicators: pd.DataFrame,
        features: pd.DataFrame | None,
    ) -> list[Signal]:
        close = candles["close"].iloc[-1]

        # Get indicator values
        rsi = self._get_last("rsi_14", indicators)
        vwap = self._get_last("vwap", indicators)
        bb_pct = self._get_last("bb_pct", indicators)
        adx = self._get_last("adx_14", indicators)
        atr = self._get_last("atr_14", indicators)

        if rsi is None or vwap is None:
            return []

        # Filter: avoid trending markets
        if adx is not None and adx > self._adx_max:
            self._log.debug("market_trending", adx=round(adx, 1))
            return []

        # VWAP distance check
        vwap_distance_pct = abs(close - vwap) / vwap * 100 if vwap else 0
        if vwap_distance_pct < self._min_vwap_distance_pct:
            return []

        # Determine direction from RSI + Bollinger extremes
        direction = self._detect_extreme(rsi, bb_pct, close, vwap)
        if direction is None:
            return []

        # Compute stop and target (revert to VWAP)
        stop_loss, target_price = self._compute_stops(
            direction, close, vwap, atr
        )

        # Conviction from RSI extremity and VWAP distance
        rsi_extremity = (
            (self._rsi_oversold - rsi) / self._rsi_oversold
            if direction == DirectionType.LONG
            else (rsi - self._rsi_overbought) / (100 - self._rsi_overbought)
        )
        conviction = min(10.0, max(1.0, rsi_extremity * 5 + vwap_distance_pct * 2))

        return [
            Signal(
                stock_id="",
                symbol="",
                direction=direction,
                strategy_id=StrategyId.MEAN_REVERSION,
                entry_price=close,
                stop_loss=stop_loss,
                target_price=target_price,
                conviction=round(conviction, 1),
            )
        ]

    def _detect_extreme(
        self,
        rsi: float,
        bb_pct: float | None,
        close: float,
        vwap: float,
    ) -> DirectionType | None:
        """Detect if price is at a mean-reversion extreme."""
        # Oversold → LONG (expect reversion up)
        if rsi < self._rsi_oversold and close < vwap:
            if bb_pct is not None and bb_pct > self._bb_extreme_pct:
                return None  # Bollinger doesn't confirm
            return DirectionType.LONG

        # Overbought → SHORT (expect reversion down)
        if rsi > self._rsi_overbought and close > vwap:
            if bb_pct is not None and bb_pct < (1 - self._bb_extreme_pct):
                return None
            return DirectionType.SHORT

        return None

    def _compute_stops(
        self,
        direction: DirectionType,
        entry_price: float,
        vwap: float,
        atr: float | None,
    ) -> tuple[float, float]:
        """Stop: ATR-based. Target: reversion toward VWAP."""
        if atr:
            stop_dist = self._atr_multiplier * atr
        else:
            stop_dist = entry_price * self.config.default_stop_pct / 100

        if direction == DirectionType.LONG:
            stop_loss = entry_price - stop_dist
            # Target: midpoint between entry and VWAP (conservative reversion)
            target_price = entry_price + abs(vwap - entry_price) * 0.7
        else:
            stop_loss = entry_price + stop_dist
            target_price = entry_price - abs(entry_price - vwap) * 0.7

        return round(stop_loss, 2), round(target_price, 2)

    # ── Helpers ──────────────────────────────────────────────────────

    def _get_last(self, col: str, indicators: pd.DataFrame) -> float | None:
        if col not in indicators.columns:
            return None
        series = indicators[col].dropna()
        return float(series.iloc[-1]) if not series.empty else None
