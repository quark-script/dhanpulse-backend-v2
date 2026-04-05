"""Opening Range Breakout (ORB) strategy.

Trades breakouts from the opening range (first N minutes of the session).
The opening range is defined as the high/low of the first `range_minutes`
(default 15) after market open at 9:15 IST.

Entry rules:
  - Price breaks above range high → LONG
  - Price breaks below range low → SHORT
  - Volume on breakout candle must exceed `volume_factor` × average volume
  - Optional VWAP alignment: LONG only if price > VWAP, SHORT only if price < VWAP

Stop/target:
  - Stop loss: ATR-based (default 1.5× ATR) from entry, or opposite side of range
  - Target: risk-reward ratio × stop distance (default 2:1)

Filters:
  - No entries before range is formed
  - No entries after `latest_entry` (default 14:00 IST for ORB)
  - Range must be at least `min_range_pct` of price (avoid tight/noisy ranges)
  - Range must not exceed `max_range_pct` (avoid gap days)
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

# Default ORB parameters
DEFAULT_RANGE_MINUTES = 15
DEFAULT_VOLUME_FACTOR = 1.2
DEFAULT_ATR_MULTIPLIER = 1.5
DEFAULT_RISK_REWARD = 2.0
DEFAULT_MIN_RANGE_PCT = 0.15
DEFAULT_MAX_RANGE_PCT = 2.0


class ORBStrategy(BaseStrategy):
    """Opening Range Breakout strategy for intraday trading.

    Parameters (via config.parameters):
        range_minutes: Opening range window in minutes (5, 15, or 30)
        volume_factor: Minimum volume ratio vs average for breakout confirmation
        atr_multiplier: ATR multiplier for stop loss calculation
        risk_reward: Target distance as multiple of stop distance
        min_range_pct: Minimum range size as % of price (filter tight ranges)
        max_range_pct: Maximum range size as % of price (filter gap days)
        use_vwap_filter: Whether to require VWAP alignment
    """

    def __init__(
        self,
        indicator_registry: IndicatorRegistry | None = None,
        range_minutes: int = DEFAULT_RANGE_MINUTES,
        volume_factor: float = DEFAULT_VOLUME_FACTOR,
        atr_multiplier: float = DEFAULT_ATR_MULTIPLIER,
        risk_reward: float = DEFAULT_RISK_REWARD,
        min_range_pct: float = DEFAULT_MIN_RANGE_PCT,
        max_range_pct: float = DEFAULT_MAX_RANGE_PCT,
        use_vwap_filter: bool = True,
    ) -> None:
        self._range_minutes = range_minutes
        self._volume_factor = volume_factor
        self._atr_multiplier = atr_multiplier
        self._risk_reward = risk_reward
        self._min_range_pct = min_range_pct
        self._max_range_pct = max_range_pct
        self._use_vwap_filter = use_vwap_filter
        super().__init__(indicator_registry=indicator_registry)

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.ORB,
            display_name=f"ORB {self._range_minutes}min",
            description=(
                f"Opening Range Breakout using {self._range_minutes}-minute range "
                f"with volume confirmation and ATR stops"
            ),
            version="1.0.0",
            interval=Interval.MIN_5,
            warmup_candles=max(20, self._range_minutes // 5 + 15),
            earliest_entry=self._range_entry_time(),
            latest_entry=time(14, 0),  # ORB stops entering after 2 PM
            force_exit_time=time(15, 15),
            default_stop_pct=0.5,
            default_target_pct=1.0,
            parameters={
                "range_minutes": self._range_minutes,
                "volume_factor": self._volume_factor,
                "atr_multiplier": self._atr_multiplier,
                "risk_reward": self._risk_reward,
                "min_range_pct": self._min_range_pct,
                "max_range_pct": self._max_range_pct,
                "use_vwap_filter": self._use_vwap_filter,
            },
        )

    @property
    def required_indicators(self) -> list[str]:
        indicators = ["atr_14"]
        if self._use_vwap_filter:
            indicators.append("vwap")
        return indicators

    # ── Core logic ───────────────────────────────────────────────────

    def _generate(
        self,
        candles: pd.DataFrame,
        indicators: pd.DataFrame,
        features: pd.DataFrame | None,
    ) -> list[Signal]:
        # Step 1: Identify opening range candles
        range_high, range_low = self._compute_opening_range(candles)
        if range_high is None or range_low is None:
            return []

        # Step 2: Validate range size
        mid_price = (range_high + range_low) / 2
        range_pct = (range_high - range_low) / mid_price * 100

        if range_pct < self._min_range_pct:
            self._log.debug("range_too_tight", range_pct=round(range_pct, 3))
            return []
        if range_pct > self._max_range_pct:
            self._log.debug("range_too_wide", range_pct=round(range_pct, 3))
            return []

        # Step 3: Look for breakout in post-range candles
        range_candle_count = self._range_minutes // 5
        post_range = candles.iloc[range_candle_count:]
        if post_range.empty:
            return []

        # Step 4: Compute average volume from range candles for comparison
        range_candles = candles.iloc[:range_candle_count]
        avg_volume = range_candles["volume"].mean()

        # Step 5: Get ATR for stop calculation
        atr_value = self._get_atr(indicators)

        # Step 6: Get VWAP for directional filter
        vwap_value = self._get_vwap(indicators) if self._use_vwap_filter else None

        # Step 7: Scan for breakout (use last candle as the current state)
        last = candles.iloc[-1]
        close = last["close"]
        volume = last["volume"]

        signal = self._check_breakout(
            close=close,
            volume=volume,
            range_high=range_high,
            range_low=range_low,
            avg_volume=avg_volume,
            atr_value=atr_value,
            vwap_value=vwap_value,
        )

        return [signal] if signal is not None else []

    def _compute_opening_range(
        self, candles: pd.DataFrame
    ) -> tuple[float | None, float | None]:
        """Compute high/low of the first N minutes.

        Assumes candles are 5-minute bars starting at 9:15 IST.
        For 15-min range: first 3 candles (9:15, 9:20, 9:25).
        """
        range_candle_count = self._range_minutes // 5
        if len(candles) <= range_candle_count:
            return None, None

        range_candles = candles.iloc[:range_candle_count]
        return float(range_candles["high"].max()), float(range_candles["low"].min())

    def _check_breakout(
        self,
        close: float,
        volume: float,
        range_high: float,
        range_low: float,
        avg_volume: float,
        atr_value: float | None,
        vwap_value: float | None,
    ) -> Signal | None:
        """Check if current price has broken out of the opening range."""
        # Volume confirmation
        if avg_volume > 0 and volume < avg_volume * self._volume_factor:
            return None

        # Determine breakout direction
        direction: DirectionType | None = None
        entry_price = close

        if close > range_high:
            direction = DirectionType.LONG
        elif close < range_low:
            direction = DirectionType.SHORT
        else:
            return None  # price inside range

        # VWAP alignment filter
        if self._use_vwap_filter and vwap_value is not None:
            if direction == DirectionType.LONG and close < vwap_value:
                return None
            if direction == DirectionType.SHORT and close > vwap_value:
                return None

        # Compute stop and target
        stop_loss, target_price = self._compute_stops(
            direction=direction,
            entry_price=entry_price,
            range_high=range_high,
            range_low=range_low,
            atr_value=atr_value,
        )

        # Conviction based on breakout strength
        range_size = range_high - range_low
        if range_size > 0:
            breakout_distance = (
                (close - range_high) if direction == DirectionType.LONG
                else (range_low - close)
            )
            breakout_strength = breakout_distance / range_size
            conviction = min(10.0, max(1.0, breakout_strength * 10 + 3))
        else:
            conviction = 3.0

        return Signal(
            stock_id="",  # filled by run()
            symbol="",    # filled by run()
            direction=direction,
            strategy_id=StrategyId.ORB,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            conviction=conviction,
        )

    def _compute_stops(
        self,
        direction: DirectionType,
        entry_price: float,
        range_high: float,
        range_low: float,
        atr_value: float | None,
    ) -> tuple[float, float]:
        """Compute stop loss and target price.

        Stop: max of (ATR-based stop, opposite side of range).
        Target: risk_reward × stop distance from entry.
        """
        if direction == DirectionType.LONG:
            # ATR-based stop
            atr_stop = (
                entry_price - self._atr_multiplier * atr_value
                if atr_value
                else entry_price * (1 - self.config.default_stop_pct / 100)
            )
            # Range-based stop (below range low)
            range_stop = range_low
            # Use the tighter (higher) stop for longs
            stop_loss = max(atr_stop, range_stop)

            stop_distance = entry_price - stop_loss
            target_price = entry_price + stop_distance * self._risk_reward
        else:
            atr_stop = (
                entry_price + self._atr_multiplier * atr_value
                if atr_value
                else entry_price * (1 + self.config.default_stop_pct / 100)
            )
            range_stop = range_high
            stop_loss = min(atr_stop, range_stop)

            stop_distance = stop_loss - entry_price
            target_price = entry_price - stop_distance * self._risk_reward

        return round(stop_loss, 2), round(target_price, 2)

    # ── Helpers ──────────────────────────────────────────────────────

    def _range_entry_time(self) -> time:
        """Earliest entry = market open + range window."""
        total_minutes = 9 * 60 + 15 + self._range_minutes
        return time(total_minutes // 60, total_minutes % 60)

    def _get_atr(self, indicators: pd.DataFrame) -> float | None:
        if "atr_14" not in indicators.columns:
            return None
        series = indicators["atr_14"].dropna()
        return float(series.iloc[-1]) if not series.empty else None

    def _get_vwap(self, indicators: pd.DataFrame) -> float | None:
        if "vwap" not in indicators.columns:
            return None
        series = indicators["vwap"].dropna()
        return float(series.iloc[-1]) if not series.empty else None
