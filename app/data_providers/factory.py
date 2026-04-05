"""Data provider factory — create provider by name."""

from __future__ import annotations

from app.core.config import settings
from app.data_providers.dhan.client import DhanClient
from app.data_providers.dhan.provider import DhanDataProvider
from app.data_providers.dhan.security_map import get_default_security_map


def create_data_provider(name: str = "dhan") -> DhanDataProvider:
    """Create a data provider instance.

    Args:
        name: Provider name. Currently only "dhan" is supported.

    Returns:
        Data provider implementing IDataProvider protocol.

    Raises:
        ValueError: If provider name is unknown.
    """
    if name == "dhan":
        client = DhanClient(
            access_token=settings.dhan_access_token,
            client_id=settings.dhan_client_id,
        )
        return DhanDataProvider(
            client=client,
            security_map=get_default_security_map(),
        )

    raise ValueError(f"Unknown data provider: {name}")
