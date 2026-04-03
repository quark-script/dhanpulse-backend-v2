"""Common API schemas."""

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: list[dict[str, str]] | None = None
    correlation_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str


class PaginatedResponse(BaseModel):
    items: list
    total: int
    limit: int
    offset: int
