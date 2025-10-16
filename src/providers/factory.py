"""Factory for creating embedding provider instances."""

from typing import Dict, Any
from .base import BaseEmbeddingProvider
from .openai_provider import OpenAIEmbeddingProvider
from .google_provider import GoogleEmbeddingProvider


class EmbeddingProviderFactory:
    """Factory class for creating embedding provider instances."""

    _embedding_providers: Dict[str, type] = {
        "openai": OpenAIEmbeddingProvider,
        "google": GoogleEmbeddingProvider,
    }

    @classmethod
    def create_embedding_provider(
        cls,
        provider_name: str,
        model_name: str,
        **kwargs
    ) -> BaseEmbeddingProvider:
        """Create an embedding provider instance."""
        if provider_name not in cls._embedding_providers:
            raise ValueError(f"Unknown embedding provider: {provider_name}")

        provider_class = cls._embedding_providers[provider_name]
        return provider_class(model_name=model_name, **kwargs)

    @classmethod
    def parse_provider_string(cls, provider_string: str) -> tuple[str, str]:
        """Parse provider string in format 'provider:model'."""
        if ":" not in provider_string:
            raise ValueError(f"Provider string must be in format 'provider:model', got: {provider_string}")

        provider_name, model_name = provider_string.split(":", 1)
        return provider_name, model_name

    @classmethod
    def create_embedding_provider_from_string(
        cls,
        provider_string: str,
        **kwargs
    ) -> BaseEmbeddingProvider:
        """Create embedding provider from string like 'openai:text-embedding-3-small'."""
        provider_name, model_name = cls.parse_provider_string(provider_string)
        return cls.create_embedding_provider(provider_name, model_name, **kwargs)
