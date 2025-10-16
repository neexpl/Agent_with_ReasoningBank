"""Google embedding provider implementation."""

import os
from typing import List, Optional

try:
    from google.cloud import aiplatform
    from vertexai.generative_models import EmbeddingModel
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False

from .base import BaseEmbeddingProvider


class GoogleEmbeddingProvider(BaseEmbeddingProvider):
    """Google embedding provider implementation."""

    def __init__(self, model_name: str, project_id: Optional[str] = None, **kwargs):
        super().__init__(model_name, **kwargs)
        if not GOOGLE_AVAILABLE:
            raise ImportError("Google Cloud libraries not available. Install with: pip install google-cloud-aiplatform")

        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        if not self.project_id:
            raise ValueError("Google Cloud project ID is required")

        # Initialize Vertex AI
        aiplatform.init(project=self.project_id)
        self.embedding_model = EmbeddingModel(self.model_name)

    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding vector for the given text."""
        try:
            # Note: Vertex AI embedding generation is synchronous
            # We'll wrap it in an async function for consistency
            import asyncio

            def _generate_embedding():
                return self.embedding_model.get_embeddings([text])[0].values

            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(None, _generate_embedding)
            return embedding
        except Exception as e:
            raise RuntimeError(f"Failed to generate Google embedding: {e}")
