"""Stock and sector domain models."""

from pydantic import BaseModel


class Stock(BaseModel):
    id: str
    symbol: str
    name: str
    sector: str | None = None
    is_active: bool = True
    dhan_security_id: str | None = None
    yahoo_symbol: str | None = None
    nse_code: str | None = None


class Sector(BaseModel):
    name: str
    stocks: list[Stock] = []
