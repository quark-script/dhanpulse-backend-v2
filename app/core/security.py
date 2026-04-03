"""Security: JWT verification, rate limiting, security headers."""

from fastapi import Depends, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.core.errors import AppException, ErrorCode

security_scheme = HTTPBearer(auto_error=False)


async def get_current_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> str:
    """Extract user ID from Supabase JWT. Returns user_id (sub claim)."""
    if credentials is None:
        raise AppException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code=ErrorCode.UNAUTHORIZED,
            message="Missing authentication token",
        )

    try:
        from jose import JWTError, jwt

        payload = jwt.decode(
            credentials.credentials,
            settings.supabase_jwt_secret,
            algorithms=["HS256"],
            options={"verify_aud": False},
        )
        user_id: str | None = payload.get("sub")
        if user_id is None:
            raise AppException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                code=ErrorCode.UNAUTHORIZED,
                message="Invalid token: missing sub claim",
            )
        return user_id
    except JWTError as e:
        raise AppException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code=ErrorCode.UNAUTHORIZED,
            message=f"Invalid token: {e}",
        ) from e


async def get_optional_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> str | None:
    """Optional auth — returns None if no token provided."""
    if credentials is None:
        return None
    return await get_current_user_id(credentials)
