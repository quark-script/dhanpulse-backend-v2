"""Tests for data provider factory."""

import pytest

from app.data_providers.dhan.provider import DhanDataProvider
from app.data_providers.factory import create_data_provider


class TestProviderFactory:
    def test_create_dhan_provider(self) -> None:
        provider = create_data_provider("dhan")
        assert isinstance(provider, DhanDataProvider)
        assert provider.name == "dhan"

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown data provider"):
            create_data_provider("nonexistent")

    def test_default_is_dhan(self) -> None:
        provider = create_data_provider()
        assert isinstance(provider, DhanDataProvider)
