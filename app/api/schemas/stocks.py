"""Stock API schemas."""

from uuid import UUID

from pydantic import BaseModel


class StockResponse(BaseModel):
    id: UUID
    symbol: str
    name: str
    sector: str | None = None
    is_active: bool

    class Config:
        from_attributes = True
