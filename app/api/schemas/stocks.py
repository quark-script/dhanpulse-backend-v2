"""Stock API schemas."""

from pydantic import BaseModel


class StockResponse(BaseModel):
    id: str
    symbol: str
    name: str
    sector: str | None = None
    is_active: bool

    class Config:
        from_attributes = True
