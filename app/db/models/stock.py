"""Stock ORM model — matches existing Supabase schema."""

from sqlalchemy import Boolean, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, TimestampMixin, UUIDMixin


class StockModel(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "stocks"

    symbol: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    sector: Mapped[str | None] = mapped_column(String(50))
    is_index: Mapped[bool] = mapped_column(Boolean, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    yahoo_symbol: Mapped[str | None] = mapped_column(String(30))
    # New columns (will be added via migration)
    nse_code: Mapped[str | None] = mapped_column(String(20))
    dhan_security_id: Mapped[str | None] = mapped_column(String(20))
