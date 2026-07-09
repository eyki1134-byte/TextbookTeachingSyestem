"""
FAISS dense vector retriever.

Performs semantic similarity search using FAISS index over embeddings.
"""

import logging
from typing import List, Tuple
import numpy as np

from src.document.indexer import DocumentIndex
from src.retrieval.embeddings import EmbeddingProvider
from src.config import VECTOR_TOP_K

logger = logging.getLogger(__name__)


class VectorRetriever:
    """
    Dense vector retriever using FAISS for approximate nearest neighbor search.

    Uses cosine similarity (inner product on L2-normalized vectors) to find
    the most semantically similar child chunks.
    """

    def __init__(
        self,
        index: DocumentIndex,
        embedding_provider: EmbeddingProvider,
        top_k: int = VECTOR_TOP_K,
    ):
        self.index = index
        self.embedding_provider = embedding_provider
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[int, float]]:
        """
        Retrieve top-k child chunk indices with similarity scores.

        Args:
            query: Search query string.
            top_k: Number of results.

        Returns:
            List of (child_chunk_index, similarity_score) tuples.
        """
        k = top_k or self.top_k

        if self.index.faiss_index is None:
            logger.warning("FAISS index not initialized")
            return []

        # Embed query
        query_embedding = self.embedding_provider.embed_query(query)
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)

        # Normalize for cosine similarity
        try:
            import faiss
            faiss.normalize_L2(query_embedding)
        except ImportError:
            raise ImportError("faiss-cpu is required")

        # Search
        scores, indices = self.index.faiss_index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.index.child_chunks):
                results.append((int(idx), float(score)))

        return results

    def search(self, query: str, top_k: int = None) -> List[dict]:
        """
        Search and return formatted results with child chunk info.

        Returns:
            List of dicts with keys: child_id, parent_id, content, score, metadata
        """
        results = self.retrieve(query, top_k)
        formatted = []

        for idx, score in results:
            child = self.index.child_chunks[idx]
            formatted.append({
                "child_id": child.chunk_id,
                "parent_id": child.parent_id,
                "content": child.content,
                "score": score,
                "retriever": "vector",
                "metadata": child.metadata,
            })

        return formatted
