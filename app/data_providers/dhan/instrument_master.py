"""Map NSE equity symbols to Dhan security IDs via the instrument master CSV.

Dhan publishes its full scrip master at DHAN_MASTER_URL; NSE publishes index
constituent lists (e.g. NIFTY 200) at NSE archives. Pure mapping logic lives
here; download + DB seeding is in scripts/seed_nifty200_stocks.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

DHAN_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
NIFTY200_LIST_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"
)


def map_symbols_to_security_ids(
    master: pd.DataFrame, symbols: list[str]
) -> tuple[dict[str, str], list[str]]:
    """Resolve symbols against NSE EQ equity rows of the Dhan master.

    Returns (symbol -> security_id as str, missing symbols in input order).
    """
    eq = master[
        (master["SEM_EXM_EXCH_ID"] == "NSE")
        & (master["SEM_SERIES"] == "EQ")
        & (master["SEM_INSTRUMENT_NAME"] == "EQUITY")
    ]
    by_symbol = dict(
        zip(
            eq["SEM_TRADING_SYMBOL"].astype(str),
            eq["SEM_SMST_SECURITY_ID"].astype(int).astype(str),
            strict=True,
        )
    )
    mapped: dict[str, str] = {}
    missing: list[str] = []
    for sym in symbols:
        if sym in by_symbol:
            mapped[sym] = by_symbol[sym]
        else:
            missing.append(sym)
    return mapped, missing
