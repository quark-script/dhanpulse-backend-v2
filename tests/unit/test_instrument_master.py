"""Tests for Dhan instrument-master symbol mapping."""

import pandas as pd

from app.data_providers.dhan.instrument_master import map_symbols_to_security_ids


def _master() -> pd.DataFrame:
    # Minimal slice of Dhan's api-scrip-master.csv shape.
    return pd.DataFrame(
        {
            "SEM_EXM_EXCH_ID": ["NSE", "NSE", "BSE", "NSE"],
            "SEM_SERIES": ["EQ", "EQ", "EQ", "BE"],
            "SEM_INSTRUMENT_NAME": ["EQUITY", "EQUITY", "EQUITY", "EQUITY"],
            "SEM_TRADING_SYMBOL": ["RELIANCE", "TCS", "RELIANCE", "SUZLON"],
            "SEM_SMST_SECURITY_ID": [2885, 11536, 500325, 12018],
        }
    )


class TestMapSymbols:
    def test_maps_nse_eq_rows(self):
        mapped, missing = map_symbols_to_security_ids(_master(), ["RELIANCE", "TCS"])
        assert mapped == {"RELIANCE": "2885", "TCS": "11536"}
        assert missing == []

    def test_ignores_bse_and_non_eq_series(self):
        mapped, missing = map_symbols_to_security_ids(_master(), ["SUZLON"])
        assert mapped == {}
        assert missing == ["SUZLON"]

    def test_missing_symbol_reported(self):
        _, missing = map_symbols_to_security_ids(_master(), ["NOSUCH"])
        assert missing == ["NOSUCH"]
