from enum import StrEnum


class ErrorCode(StrEnum):
    # Market data errors
    DATA_PROVIDER_ERROR = "DATA_PROVIDER_ERROR"
    STALE_DATA = "STALE_DATA"
    INVALID_CANDLE = "INVALID_CANDLE"

    # Prediction errors
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    NO_ACTIVE_STOCKS = "NO_ACTIVE_STOCKS"

    # Execution errors
    ORDER_REJECTED = "ORDER_REJECTED"
    BROKER_ERROR = "BROKER_ERROR"
    RISK_LIMIT_EXCEEDED = "RISK_LIMIT_EXCEEDED"
    CIRCUIT_BREAKER_TRIPPED = "CIRCUIT_BREAKER_TRIPPED"

    # General
    NOT_FOUND = "NOT_FOUND"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"


class AppException(Exception):
    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        details: list[dict[str, str]] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        super().__init__(message)
