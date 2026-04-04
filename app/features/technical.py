"""Technical indicator features — wraps indicators into ML-ready columns."""

import pandas as pd

from app.indicators.adx import ADXIndicator
from app.indicators.atr import ATRIndicator
from app.indicators.bollinger import BollingerBands
from app.indicators.ema import EMACrossover
from app.indicators.macd import MACDIndicator
from app.indicators.rsi import RSIIndicator
from app.indicators.stochastic import StochasticIndicator
from app.indicators.supertrend import SupertrendIndicator

COLUMNS = [
    "rsi_14",
    "ema_9",
    "ema_21",
    "ema_cross",
    "macd_val",
    "macd_signal",
    "macd_hist",
    "bb_upper",
    "bb_lower",
    "bb_width",
    "bb_pct",
    "adx_14",
    "di_plus",
    "di_minus",
    "supertrend_dir",
    "stoch_k",
    "stoch_d",
]


class TechnicalFeatures:
    def __init__(self) -> None:
        self._rsi = RSIIndicator(period=14)
        self._ema = EMACrossover(fast=9, slow=21)
        self._macd = MACDIndicator()
        self._bb = BollingerBands()
        self._adx = ADXIndicator()
        self._supertrend = SupertrendIndicator()
        self._stoch = StochasticIndicator()
        self._atr = ATRIndicator()

    @property
    def name(self) -> str:
        return "technical"

    @property
    def columns(self) -> list[str]:
        return COLUMNS

    def compute(self, candles: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=candles.index)

        # RSI
        result["rsi_14"] = self._rsi.compute(candles)

        # EMA crossover
        ema = self._ema.compute(candles)
        result["ema_9"] = ema.get("ema_9")
        result["ema_21"] = ema.get("ema_21")
        # Normalized crossover spread: (fast - slow) / slow * 100
        result["ema_cross"] = (
            (result["ema_9"] - result["ema_21"]) / result["ema_21"] * 100
        )

        # MACD
        macd = self._macd.compute(candles)
        result["macd_val"] = macd.get("macd")
        result["macd_signal"] = macd.get("macd_signal")
        result["macd_hist"] = macd.get("macd_hist")

        # Bollinger Bands
        bb = self._bb.compute(candles)
        result["bb_upper"] = bb.get("bb_upper")
        result["bb_lower"] = bb.get("bb_lower")
        result["bb_width"] = bb.get("bb_width")
        result["bb_pct"] = bb.get("bb_pct")

        # ADX
        adx = self._adx.compute(candles)
        result["adx_14"] = adx.get("adx_14")
        result["di_plus"] = adx.get("di_plus")
        result["di_minus"] = adx.get("di_minus")

        # Supertrend
        st = self._supertrend.compute(candles)
        result["supertrend_dir"] = st.get("supertrend_dir")

        # Stochastic
        stoch = self._stoch.compute(candles)
        result["stoch_k"] = stoch.get("stoch_k")
        result["stoch_d"] = stoch.get("stoch_d")

        return result
