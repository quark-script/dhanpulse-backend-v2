"""Trend following strategy.

Trades in the direction of the established trend using EMA crossover
for direction, VWAP for continuation confirmation, and ADX for trend
strength filtering.

Entry rules:
  - EMA fast > EMA slow → bullish bias
  - Price above VWAP → LONG confirmation (below → SHORT)
  - ADX > threshold (default 20) → trend is strong enough to trade
  - Supertrend alignment as additional confirmation

Stop/target:
  - Stop: ATR-based from entry (default 2× ATR)
  - Target: risk-reward × stop distance (default 2:1)

Filters:
  - ADX must exceed minimum threshold (weak trends filtered)
  - EMA and VWAP must agree on direction
  - Minimum 2 out of 3 confirmations required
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

DEFAULT_ADX_THRESHOLD = 20.0
DEFAULT_ATR_MULTIPLIER = 2.0
DEFAULT_RISK_REWARD = 2.0
DEFAULT_MIN_CONFIRMATIONS = 2


class TrendFollowingStrategy(BaseStrategy):
    """Trend following strategy using EMA/VWAP/ADX/Supertrend.

    Parameters:
        adx_threshold: Minimum ADX value to consider trend tradeable
        atr_multiplier: ATR multiplier for stop loss
        risk_reward: Target as multiple of stop distance
        min_confirmations: Minimum bullish/bearish indicator agreements
        ema_fast: Fast EMA period
        ema_slow: Slow EMA period
    """

    def __init__(
        self,
        indicator_registry: IndicatorRegistry | None = None,
        adx_threshold: float = DEFAULT_ADX_THRESHOLD,
        atr_multiplier: float = DEFAULT_ATR_MULTIPLIER,
        risk_reward: float = DEFAULT_RISK_REWARD,
        min_confirmations: int = DEFAULT_MIN_CONFIRMATIONS,
        ema_fast: int = 9,
        ema_slow: int = 21,
    ) -> None:
        self._adx_threshold = adx_threshold
        self._atr_multiplier = atr_multiplier
        self._risk_reward = risk_reward
        self._min_confirmations = min_confirmations
        self._ema_fast = ema_fast
        self._ema_slow = ema_slow
        super().__init__(indicator_registry=indicator_registry)

    def _build_config(self) -> StrategyConfig:
        return StrategyConfig(
            strategy_id=StrategyId.TREND_FOLLOWING,
            display_name="Trend Following",
            description=(
                f"EMA({self._ema_fast}/{self._ema_slow}) crossover with "
                f"VWAP continuation and ADX>{self._adx_threshold} filter"
            ),
            version="1.0.0",
            interval=Interval.MIN_5,
            warmup_candles=max(30, self._ema_slow + 10),
            earliest_entry=time(9, 45),  # let trend establish after open
            latest_entry=time(14, 30),
            force_exit_time=time(15, 15),
            parameters={
                "adx_threshold": self._adx_threshold,
                "atr_multiplier": self._atr_multiplier,
                "risk_reward": self._risk_reward,
                "min_confirmations": self._min_confirmations,
                "ema_fast": self._ema_fast,
                "ema_slow": self._ema_slow,
            },
        )

    @property
    def required_indicators(self) -> list[str]:
        return [
            f"ema_{self._ema_fast}_{self._ema_slow}",
            "vwap",
            f"adx_{14}",
            "atr_14",
            "supertrend",
        ]

    # ── Core logic ───────────────────────────────────────────────────

    def _generate(
        self,
        candles: pd.DataFrame,
        indicators: pd.DataFrame,
        features: pd.DataFrame | None,
    ) -> list[Signal]:
        close = candles["close"].iloc[-1]

        # Gather directional votes from each indicator
        votes = self._collect_votes(indicators, close)
        if votes is None:
            return []

        bullish = sum(1 for v in votes.values() if v > 0)
        bearish = sum(1 for v in votes.values() if v < 0)

        # Need minimum confirmations
        if max(bullish, bearish) < self._min_confirmations:
            self._log.debug(
                "insufficient_confirmations",
                bullish=bullish,
                bearish=bearish,
                required=self._min_confirmations,
            )
            return []

        # Check ADX for trend strength
        adx_value = self._get_adx(indicators)
        if adx_value is not None and adx_value < self._adx_threshold:
            self._log.debug("weak_trend", adx=round(adx_value, 1))
            return []

        # Determine direction
        if bullish > bearish:
            direction = DirectionType.LONG
        elif bearish > bullish:
            direction = DirectionType.SHORT
        else:
            return []  # tie — no trade

        # Compute stops
        atr_value = self._get_atr(indicators)
        stop_loss, target_price = self._compute_stops(direction, close, atr_value)

        # Conviction: more confirmations and higher ADX = higher conviction
        confirmation_score = max(bullish, bearish) / len(votes) * 5
        adx_score = min(5.0, (adx_value - self._adx_threshold) / 10) if adx_value else 0
        conviction = min(10.0, max(1.0, confirmation_score + adx_score))

        return [
            Signal(
                stock_id="",
                symbol="",
                direction=direction,
                strategy_id=StrategyId.TREND_FOLLOWING,
                entry_price=close,
                stop_loss=stop_loss,
                target_price=target_price,
                conviction=round(conviction, 1),
            )
        ]

    def _collect_votes(
        self, indicators: pd.DataFrame, close: float
    ) -> dict[str, float] | None:
        """Collect directional votes from each indicator. Returns None if data missing."""
        votes: dict[str, float] = {}

        # EMA crossover vote
        ema_fast_col = f"ema_{self._ema_fast}"
        ema_slow_col = f"ema_{self._ema_slow}"
        if ema_fast_col in indicators.columns and ema_slow_col in indicators.columns:
            fast = indicators[ema_fast_col].dropna()
            slow = indicators[ema_slow_col].dropna()
            if not fast.empty and not slow.empty:
                votes["ema"] = 1.0 if fast.iloc[-1] > slow.iloc[-1] else -1.0

        # VWAP vote
        if "vwap" in indicators.columns:
            vwap = indicators["vwap"].dropna()
            if not vwap.empty:
                votes["vwap"] = 1.0 if close > vwap.iloc[-1] else -1.0

        # Supertrend vote
        if "supertrend_dir" in indicators.columns:
            st_dir = indicators["supertrend_dir"].dropna()
            if not st_dir.empty:
                votes["supertrend"] = 1.0 if st_dir.iloc[-1] == 1 else -1.0

        # DI+/DI- vote (from ADX)
        if "di_plus" in indicators.columns and "di_minus" in indicators.columns:
            di_plus = indicators["di_plus"].dropna()
            di_minus = indicators["di_minus"].dropna()
            if not di_plus.empty and not di_minus.empty:
                votes["di"] = 1.0 if di_plus.iloc[-1] > di_minus.iloc[-1] else -1.0

        if not votes:
            self._log.warning("no_indicator_data")
            return None

        return votes

    def _compute_stops(
        self,
        direction: DirectionType,
        entry_price: float,
        atr_value: float | None,
    ) -> tuple[float, float]:
        if atr_value:
            stop_dist = self._atr_multiplier * atr_value
        else:
            stop_dist = entry_price * self.config.default_stop_pct / 100

        if direction == DirectionType.LONG:
            stop_loss = entry_price - stop_dist
            target_price = entry_price + stop_dist * self._risk_reward
        else:
            stop_loss = entry_price + stop_dist
            target_price = entry_price - stop_dist * self._risk_reward

        return round(stop_loss, 2), round(target_price, 2)

    # ── Helpers ──────────────────────────────────────────────────────

    def _get_adx(self, indicators: pd.DataFrame) -> float | None:
        col = "adx_14"
        if col not in indicators.columns:
            return None
        series = indicators[col].dropna()
        return float(series.iloc[-1]) if not series.empty else None

    def _get_atr(self, indicators: pd.DataFrame) -> float | None:
        if "atr_14" not in indicators.columns:
            return None
        series = indicators["atr_14"].dropna()
        return float(series.iloc[-1]) if not series.empty else None
