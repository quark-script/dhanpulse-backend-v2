"""Dependency injection — singletons and type aliases for route signatures."""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user_id, get_optional_user_id
from app.db.session import get_db_session

# Database session (per-request)
DBSessionDep = Annotated[AsyncSession, Depends(get_db_session)]

# Auth
CurrentUserIdDep = Annotated[str, Depends(get_current_user_id)]
OptionalUserIdDep = Annotated[str | None, Depends(get_optional_user_id)]
