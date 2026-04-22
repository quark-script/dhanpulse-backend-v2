"""Dhan security ID mapping for NIFTY 50 stocks and key indices.

Maps trading symbols to Dhan security IDs, exchange segments, and instrument
types. Can be refreshed from Dhan's scrip master CSV at:
  https://images.dhan.co/api-data/api-scrip-master.csv

Source: Dhan API scrip master (columns: SEM_SMST_SECURITY_ID, SEM_TRADING_SYMBOL)
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SecurityInfo:
    """Information needed to call Dhan API for a security."""

    security_id: str
    symbol: str
    exchange_segment: str  # NSE_EQ, IDX_I, etc.
    instrument: str  # EQUITY, INDEX, etc.
    name: str = ""


# --- Indices ---
NIFTY_50 = SecurityInfo("13", "NIFTY", "IDX_I", "INDEX", "NIFTY 50")
BANK_NIFTY = SecurityInfo("25", "BANKNIFTY", "IDX_I", "INDEX", "Bank NIFTY")
INDIA_VIX = SecurityInfo("21", "INDIA VIX", "IDX_I", "INDEX", "India VIX")

# --- NIFTY 50 Constituents (NSE Equity) ---
# Updated from Dhan scrip master. NIFTY 50 composition changes periodically;
# update this list when NSE announces changes.
NIFTY_50_STOCKS: dict[str, SecurityInfo] = {
    "ADANIENT": SecurityInfo("25", "ADANIENT", "NSE_EQ", "EQUITY", "Adani Enterprises"),
    "ADANIPORTS": SecurityInfo(
        "15083", "ADANIPORTS", "NSE_EQ", "EQUITY", "Adani Ports & SEZ"
    ),
    "APOLLOHOSP": SecurityInfo(
        "157", "APOLLOHOSP", "NSE_EQ", "EQUITY", "Apollo Hospitals"
    ),
    "ASIANPAINT": SecurityInfo("236", "ASIANPAINT", "NSE_EQ", "EQUITY", "Asian Paints"),
    "AXISBANK": SecurityInfo("5900", "AXISBANK", "NSE_EQ", "EQUITY", "Axis Bank"),
    "BAJAJ-AUTO": SecurityInfo("16669", "BAJAJ-AUTO", "NSE_EQ", "EQUITY", "Bajaj Auto"),
    "BAJFINANCE": SecurityInfo(
        "317", "BAJFINANCE", "NSE_EQ", "EQUITY", "Bajaj Finance"
    ),
    "BAJAJFINSV": SecurityInfo(
        "16675", "BAJAJFINSV", "NSE_EQ", "EQUITY", "Bajaj Finserv"
    ),
    "BEL": SecurityInfo("383", "BEL", "NSE_EQ", "EQUITY", "Bharat Electronics"),
    "BHARTIARTL": SecurityInfo(
        "10604", "BHARTIARTL", "NSE_EQ", "EQUITY", "Bharti Airtel"
    ),
    "BPCL": SecurityInfo("526", "BPCL", "NSE_EQ", "EQUITY", "Bharat Petroleum"),
    "BRITANNIA": SecurityInfo(
        "547", "BRITANNIA", "NSE_EQ", "EQUITY", "Britannia Industries"
    ),
    "CIPLA": SecurityInfo("694", "CIPLA", "NSE_EQ", "EQUITY", "Cipla"),
    "COALINDIA": SecurityInfo("20374", "COALINDIA", "NSE_EQ", "EQUITY", "Coal India"),
    "DIVISLAB": SecurityInfo(
        "10940", "DIVISLAB", "NSE_EQ", "EQUITY", "Divi's Laboratories"
    ),
    "DRREDDY": SecurityInfo(
        "881", "DRREDDY", "NSE_EQ", "EQUITY", "Dr. Reddy's Laboratories"
    ),
    "EICHERMOT": SecurityInfo("910", "EICHERMOT", "NSE_EQ", "EQUITY", "Eicher Motors"),
    "ETERNAL": SecurityInfo("5097", "ETERNAL", "NSE_EQ", "EQUITY", "Eternal (Zomato)"),
    "GRASIM": SecurityInfo("1232", "GRASIM", "NSE_EQ", "EQUITY", "Grasim Industries"),
    "HCLTECH": SecurityInfo("7229", "HCLTECH", "NSE_EQ", "EQUITY", "HCL Technologies"),
    "HDFCBANK": SecurityInfo("1333", "HDFCBANK", "NSE_EQ", "EQUITY", "HDFC Bank"),
    "HDFCLIFE": SecurityInfo(
        "467", "HDFCLIFE", "NSE_EQ", "EQUITY", "HDFC Life Insurance"
    ),
    "HEROMOTOCO": SecurityInfo(
        "1348", "HEROMOTOCO", "NSE_EQ", "EQUITY", "Hero MotoCorp"
    ),
    "HINDALCO": SecurityInfo(
        "1363", "HINDALCO", "NSE_EQ", "EQUITY", "Hindalco Industries"
    ),
    "HINDUNILVR": SecurityInfo(
        "1394", "HINDUNILVR", "NSE_EQ", "EQUITY", "Hindustan Unilever"
    ),
    "ICICIBANK": SecurityInfo("4963", "ICICIBANK", "NSE_EQ", "EQUITY", "ICICI Bank"),
    "INDUSINDBK": SecurityInfo(
        "5258", "INDUSINDBK", "NSE_EQ", "EQUITY", "IndusInd Bank"
    ),
    "INFY": SecurityInfo("1594", "INFY", "NSE_EQ", "EQUITY", "Infosys"),
    "ITC": SecurityInfo("1660", "ITC", "NSE_EQ", "EQUITY", "ITC"),
    "JIOFIN": SecurityInfo(
        "18143", "JIOFIN", "NSE_EQ", "EQUITY", "Jio Financial Services"
    ),
    "JSWSTEEL": SecurityInfo("11723", "JSWSTEEL", "NSE_EQ", "EQUITY", "JSW Steel"),
    "KOTAKBANK": SecurityInfo(
        "1922", "KOTAKBANK", "NSE_EQ", "EQUITY", "Kotak Mahindra Bank"
    ),
    "LT": SecurityInfo("11483", "LT", "NSE_EQ", "EQUITY", "Larsen & Toubro"),
    "LTIM": SecurityInfo("17818", "LTIM", "NSE_EQ", "EQUITY", "LTIMindtree"),
    "M&M": SecurityInfo("2031", "M&M", "NSE_EQ", "EQUITY", "Mahindra & Mahindra"),
    "MARUTI": SecurityInfo("10999", "MARUTI", "NSE_EQ", "EQUITY", "Maruti Suzuki"),
    "NESTLEIND": SecurityInfo("17963", "NESTLEIND", "NSE_EQ", "EQUITY", "Nestle India"),
    "NTPC": SecurityInfo("11630", "NTPC", "NSE_EQ", "EQUITY", "NTPC"),
    "ONGC": SecurityInfo("2475", "ONGC", "NSE_EQ", "EQUITY", "Oil & Natural Gas Corp"),
    "POWERGRID": SecurityInfo(
        "14977", "POWERGRID", "NSE_EQ", "EQUITY", "Power Grid Corp"
    ),
    "RELIANCE": SecurityInfo(
        "2885", "RELIANCE", "NSE_EQ", "EQUITY", "Reliance Industries"
    ),
    "SBILIFE": SecurityInfo(
        "21808", "SBILIFE", "NSE_EQ", "EQUITY", "SBI Life Insurance"
    ),
    "SBIN": SecurityInfo("3045", "SBIN", "NSE_EQ", "EQUITY", "State Bank of India"),
    "SHRIRAMFIN": SecurityInfo(
        "4306", "SHRIRAMFIN", "NSE_EQ", "EQUITY", "Shriram Finance"
    ),
    "SUNPHARMA": SecurityInfo("3351", "SUNPHARMA", "NSE_EQ", "EQUITY", "Sun Pharma"),
    "TATACONSUM": SecurityInfo(
        "3432", "TATACONSUM", "NSE_EQ", "EQUITY", "Tata Consumer Products"
    ),
    "TATASTEEL": SecurityInfo("3499", "TATASTEEL", "NSE_EQ", "EQUITY", "Tata Steel"),
    "TCS": SecurityInfo(
        "11536", "TCS", "NSE_EQ", "EQUITY", "Tata Consultancy Services"
    ),
    "TECHM": SecurityInfo("13538", "TECHM", "NSE_EQ", "EQUITY", "Tech Mahindra"),
    "TITAN": SecurityInfo("3506", "TITAN", "NSE_EQ", "EQUITY", "Titan Company"),
    "TRENT": SecurityInfo("1964", "TRENT", "NSE_EQ", "EQUITY", "Trent"),
    "ULTRACEMCO": SecurityInfo(
        "11532", "ULTRACEMCO", "NSE_EQ", "EQUITY", "UltraTech Cement"
    ),
    "WIPRO": SecurityInfo("3787", "WIPRO", "NSE_EQ", "EQUITY", "Wipro"),
}

# Combined map of all tracked securities
ALL_SECURITIES: dict[str, SecurityInfo] = {
    "NIFTY": NIFTY_50,
    "BANKNIFTY": BANK_NIFTY,
    "INDIA VIX": INDIA_VIX,
    **NIFTY_50_STOCKS,
}


class SecurityMap:
    """Lookup Dhan security info by symbol.

    Uses the hardcoded NIFTY 50 map by default. Can be extended by loading
    from the Dhan scrip master CSV for additional stocks.
    """

    def __init__(self) -> None:
        self._map: dict[str, SecurityInfo] = dict(ALL_SECURITIES)

    def get(self, symbol: str) -> SecurityInfo | None:
        return self._map.get(symbol.upper())

    def get_or_raise(self, symbol: str) -> SecurityInfo:
        info = self.get(symbol)
        if info is None:
            raise KeyError(f"Unknown symbol: {symbol}")
        return info

    def add(self, symbol: str, info: SecurityInfo) -> None:
        self._map[symbol.upper()] = info

    @property
    def nifty50_symbols(self) -> list[str]:
        return list(NIFTY_50_STOCKS.keys())

    @property
    def all_symbols(self) -> list[str]:
        return list(self._map.keys())

    def get_by_security_id(self, security_id: str) -> SecurityInfo | None:
        for info in self._map.values():
            if info.security_id == security_id:
                return info
        return None

    def load_from_csv(self, csv_path: str | Path) -> int:
        """Load additional securities from Dhan scrip master CSV.

        Only loads NSE equity entries. Returns count of securities added.
        """
        added = 0
        path = Path(csv_path)
        if not path.exists():
            logger.warning("Scrip master CSV not found: %s", path)
            return 0

        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (
                    row.get("SEM_EXM_EXCH_ID") == "NSE"
                    and row.get("SEM_INSTRUMENT_NAME") == "EQUITY"
                ):
                    symbol = row.get("SEM_TRADING_SYMBOL", "")
                    sec_id = row.get("SEM_SMST_SECURITY_ID", "")
                    name = row.get("SM_SYMBOL_NAME", "")
                    if symbol and sec_id and symbol not in self._map:
                        self._map[symbol] = SecurityInfo(
                            security_id=sec_id,
                            symbol=symbol,
                            exchange_segment="NSE_EQ",
                            instrument="EQUITY",
                            name=name,
                        )
                        added += 1

        logger.info("Loaded %d additional securities from CSV", added)
        return added

    def to_dhan_instrument_list(self, symbols: list[str]) -> dict[str, list[int]]:
        """Convert symbols to Dhan API instrument format.

        Returns: {"NSE_EQ": [sec_id1, sec_id2, ...], "IDX_I": [...]}
        """
        result: dict[str, list[int]] = {}
        for symbol in symbols:
            info = self.get(symbol)
            if info is None:
                logger.warning("Symbol not found in security map: %s", symbol)
                continue
            segment = info.exchange_segment
            if segment not in result:
                result[segment] = []
            result[segment].append(int(info.security_id))
        return result


def get_default_security_map() -> SecurityMap:
    """Factory that returns a SecurityMap with NIFTY 50 + indices."""
    return SecurityMap()
