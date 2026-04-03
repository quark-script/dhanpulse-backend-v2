"""Market constants and thresholds for Indian equities."""

from zoneinfo import ZoneInfo

# Timezone
IST = ZoneInfo("Asia/Kolkata")

# Market hours (IST)
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30

# Noise windows — avoid trading during these
OPENING_NOISE_END_MINUTE = 30  # 9:15 - 9:30
CLOSING_NOISE_START_HOUR = 14
CLOSING_NOISE_START_MINUTE = 30  # 2:30 PM onwards

# Must square off intraday positions before close
SQUARE_OFF_HOUR = 15
SQUARE_OFF_MINUTE = 15  # 3:15 PM

# Cost model defaults (Dhan intraday equity on NSE)
BROKERAGE_PER_ORDER = 20.0  # Rs 20 flat or 0.03%, whichever is lower
BROKERAGE_PCT_CAP = 0.03  # 0.03% cap
STT_SELL_PCT = 0.025  # 0.025% on sell turnover
NSE_TRANSACTION_PCT = 0.00325  # 0.00325% on total turnover
SEBI_FEE_PCT = 0.0001  # 0.0001% on total turnover
STAMP_DUTY_PCT = 0.003  # ~0.003% on buy turnover (varies by state)
GST_PCT = 18.0  # 18% on (brokerage + transaction charges)

# Minimum profitable move (above cost floor)
MIN_PROFITABLE_MOVE_PCT = 0.10

# NIFTY 50 stock count
NIFTY_50_COUNT = 50

# Data provider rate limits
DHAN_RATE_LIMIT_PER_SEC = 5
DHAN_DAILY_LIMIT = 100_000
DHAN_MAX_HISTORY_DAYS = 90  # per request for intraday

# Candle intervals (minutes)
VALID_INTERVALS = [1, 5, 15, 25, 60]
DEFAULT_INTERVAL = 5
