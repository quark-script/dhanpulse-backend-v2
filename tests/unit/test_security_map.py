"""Tests for Dhan security ID mapping."""

import pytest

from app.data_providers.dhan.security_map import (
    ALL_SECURITIES,
    BANK_NIFTY,
    INDIA_VIX,
    NIFTY_50,
    NIFTY_50_STOCKS,
    SecurityInfo,
    SecurityMap,
    get_default_security_map,
)


class TestSecurityInfo:
    def test_frozen_dataclass(self) -> None:
        info = SecurityInfo("123", "TEST", "NSE_EQ", "EQUITY", "Test Stock")
        assert info.security_id == "123"
        assert info.symbol == "TEST"
        with pytest.raises(AttributeError):
            info.security_id = "456"  # type: ignore[misc]


class TestNifty50Constants:
    def test_nifty50_index(self) -> None:
        assert NIFTY_50.security_id == "13"
        assert NIFTY_50.exchange_segment == "IDX_I"
        assert NIFTY_50.instrument == "INDEX"

    def test_bank_nifty(self) -> None:
        assert BANK_NIFTY.security_id == "25"
        assert BANK_NIFTY.exchange_segment == "IDX_I"

    def test_india_vix(self) -> None:
        assert INDIA_VIX.security_id == "21"
        assert INDIA_VIX.instrument == "INDEX"

    def test_nifty50_stock_count(self) -> None:
        # NIFTY 50 has ~50 constituents (may vary slightly)
        assert len(NIFTY_50_STOCKS) >= 48

    def test_key_stocks_present(self) -> None:
        key_stocks = [
            "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
            "SBIN", "BHARTIARTL", "ITC", "KOTAKBANK", "LT",
        ]
        for symbol in key_stocks:
            assert symbol in NIFTY_50_STOCKS, f"Missing: {symbol}"

    def test_all_stocks_are_nse_equity(self) -> None:
        for symbol, info in NIFTY_50_STOCKS.items():
            assert info.exchange_segment == "NSE_EQ", f"{symbol} not NSE_EQ"
            assert info.instrument == "EQUITY", f"{symbol} not EQUITY"

    def test_security_ids_are_strings(self) -> None:
        for symbol, info in NIFTY_50_STOCKS.items():
            assert isinstance(info.security_id, str)
            assert info.security_id.isdigit(), f"{symbol} ID not numeric"

    def test_reliance_details(self) -> None:
        r = NIFTY_50_STOCKS["RELIANCE"]
        assert r.security_id == "2885"
        assert r.symbol == "RELIANCE"

    def test_tcs_details(self) -> None:
        t = NIFTY_50_STOCKS["TCS"]
        assert t.security_id == "11536"

    def test_all_securities_includes_indices(self) -> None:
        assert "NIFTY" in ALL_SECURITIES
        assert "BANKNIFTY" in ALL_SECURITIES
        assert "INDIA VIX" in ALL_SECURITIES
        assert "RELIANCE" in ALL_SECURITIES


class TestSecurityMap:
    def test_get_known_symbol(self) -> None:
        smap = SecurityMap()
        info = smap.get("RELIANCE")
        assert info is not None
        assert info.security_id == "2885"

    def test_get_case_insensitive(self) -> None:
        smap = SecurityMap()
        info = smap.get("reliance")
        assert info is not None
        assert info.symbol == "RELIANCE"

    def test_get_unknown_returns_none(self) -> None:
        smap = SecurityMap()
        assert smap.get("NONEXISTENT") is None

    def test_get_or_raise_known(self) -> None:
        smap = SecurityMap()
        info = smap.get_or_raise("TCS")
        assert info.security_id == "11536"

    def test_get_or_raise_unknown(self) -> None:
        smap = SecurityMap()
        with pytest.raises(KeyError, match="Unknown symbol"):
            smap.get_or_raise("NONEXISTENT")

    def test_add_custom_security(self) -> None:
        smap = SecurityMap()
        custom = SecurityInfo("99999", "CUSTOM", "NSE_EQ", "EQUITY", "Custom")
        smap.add("CUSTOM", custom)
        assert smap.get("CUSTOM") is custom

    def test_nifty50_symbols(self) -> None:
        smap = SecurityMap()
        symbols = smap.nifty50_symbols
        assert "RELIANCE" in symbols
        assert len(symbols) >= 48

    def test_all_symbols_includes_indices(self) -> None:
        smap = SecurityMap()
        all_sym = smap.all_symbols
        assert "NIFTY" in all_sym
        assert "RELIANCE" in all_sym

    def test_get_by_security_id(self) -> None:
        smap = SecurityMap()
        info = smap.get_by_security_id("2885")
        assert info is not None
        assert info.symbol == "RELIANCE"

    def test_get_by_security_id_unknown(self) -> None:
        smap = SecurityMap()
        assert smap.get_by_security_id("999999") is None

    def test_to_dhan_instrument_list(self) -> None:
        smap = SecurityMap()
        result = smap.to_dhan_instrument_list(["RELIANCE", "NIFTY"])
        assert "NSE_EQ" in result
        assert 2885 in result["NSE_EQ"]
        assert "IDX_I" in result
        assert 13 in result["IDX_I"]

    def test_to_dhan_instrument_list_unknown_symbol(self) -> None:
        smap = SecurityMap()
        result = smap.to_dhan_instrument_list(["NONEXISTENT"])
        assert result == {}

    def test_default_factory(self) -> None:
        smap = get_default_security_map()
        assert isinstance(smap, SecurityMap)
        assert smap.get("HDFCBANK") is not None
