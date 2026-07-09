"""
Embedding model wrapper supporting both OpenAI API and local models.

Provides a unified interface for generating embeddings from text.
"""

import logging
from typing import List, Union
import numpy as np

from src.config import (
    EMBEDDING_PROVIDER,
    EMBEDDING_MODEL,
    EMBEDDING_API_KEY,
    EMBEDDING_DIMENSION,
    LLM_BASE_URL,
)

logger = logging.getLogger(__name__)


class EmbeddingProvider:
    """Unified embedding interface."""

    def __init__(
        self,
        provider: str = EMBEDDING_PROVIDER,
        model: str = EMBEDDING_MODEL,
        api_key: str = EMBEDDING_API_KEY,
        dimension: int = EMBEDDING_DIMENSION,
    ):
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.dimension = dimension
        self._model = self._init_model()

    def _init_model(self):
        if self.provider == "openai":
            return _OpenAIEmbedding(self.model, self.api_key, self.dimension)
        elif self.provider == "local":
            return _LocalEmbedding(self.model)
        else:
            raise ValueError(f"Unknown embedding provider: {self.provider}")

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for one or more texts.

        Args:
            texts: A single string or list of strings.

        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        return self._model.embed(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query string."""
        return self.embed(query)[0]

    def embed_documents(self, documents: List[str]) -> np.ndarray:
        """Generate embeddings for a list of documents."""
        return self.embed(documents)


class _OpenAIEmbedding:
    """OpenAI Embedding API wrapper."""

    def __init__(self, model: str, api_key: str, dimension: int):
        self.model = model
        self.api_key = api_key
        self.dimension = dimension

    def embed(self, texts: List[str]) -> np.ndarray:
        from openai import OpenAI

        base_url = LLM_BASE_URL.strip() if LLM_BASE_URL else None
        client = OpenAI(api_key=self.api_key, base_url=base_url or None)

        # Process in batches of 100 to avoid rate limits
        batch_size = 100
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = client.embeddings.create(model=self.model, input=batch)
            # Preserve order
            batch_embs = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embs)

        return np.array(all_embeddings, dtype=np.float32)


class _LocalEmbedding:
    """
    Local embedding model using sentence-transformers.

    Supports models like:
    - BAAI/bge-small-zh-v1.5  (Chinese-optimized)
    - BAAI/bge-large-zh-v1.5
    - sentence-transformers/all-MiniLM-L6-v2
    - intfloat/multilingual-e5-large
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
            logger.info(f"Loaded local embedding model: {model_name}")
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install: pip install sentence-transformers"
            )

    def embed(self, texts: List[str]) -> np.ndarray:
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return np.array(embeddings, dtype=np.float32)
