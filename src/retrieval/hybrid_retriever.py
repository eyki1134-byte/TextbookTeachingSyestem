"""
Hybrid retriever: combines BM25 and vector search with RRF fusion.

Reciprocal Rank Fusion (RRF) merges rankings from multiple retrievers:
    RRF(d) = Σ 1 / (k + rank_i(d))

Where k=60 (smoothing constant) and rank_i(d) is the rank of document d
in the result list from retriever i.

The hybrid approach combines:
- BM25: exact keyword matching (good for technical terms)
- Vector: semantic similarity (good for conceptual queries)
"""

import logging
from typing import List, Optional, Tuple
from dataclasses import dataclass, field

from src.document.indexer import DocumentIndex
from src.retrieval.embeddings import EmbeddingProvider
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_retriever import VectorRetriever
from src.config import HYBRID_TOP_K, RRF_K

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """A single retrieval result."""

    child_id: str
    parent_id: Optional[str]
    content: str            # Child chunk content
    parent_content: str = ""  # Parent chunk content (full context)
    score: float = 0.0
    rrf_score: float = 0.0
    retriever: str = ""     # "bm25", "vector", or "hybrid"
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "child_id": self.child_id,
            "parent_id": self.parent_id,
            "content": self.parent_content or self.content,
            "child_content": self.content,
            "score": self.score,
            "rrf_score": self.rrf_score,
            "retriever": self.retriever,
            "metadata": self.metadata,
        }


class HybridRetriever:
    """
    Hybrid retriever combining BM25 + Vector search with RRF fusion.

    Usage:
        retriever = HybridRetriever(index, embedding_provider)
        results = retriever.search("What is a neural network?")
        # results contains RRF-fused, deduplicated, and sorted results
    """

    def __init__(
        self,
        index: DocumentIndex,
        embedding_provider: EmbeddingProvider,
        bm25_top_k: int = 10,
        vector_top_k: int = 10,
        hybrid_top_k: int = HYBRID_TOP_K,
        rrf_k: int = RRF_K,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
    ):
        self.index = index
        self.bm25 = BM25Retriever(index, top_k=bm25_top_k)
        self.vector = VectorRetriever(index, embedding_provider, top_k=vector_top_k)
        self.hybrid_top_k = hybrid_top_k
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def search(
        self,
        query: str,
        top_k: int = None,
        return_parents: bool = True,
    ) -> List[RetrievalResult]:
        """
        Execute hybrid search with RRF fusion.

        Args:
            query: Search query.
            top_k: Number of final results to return.
            return_parents: If True, replace child content with parent content.

        Returns:
            List of RetrievalResult sorted by RRF score descending.
        """
        k = top_k or self.hybrid_top_k

        # Run both retrievers
        bm25_results = self.bm25.search(query, top_k=self.bm25.top_k)
        vector_results = self.vector.search(query, top_k=self.vector.top_k)

        # Apply RRF fusion
        fused = self._rrf_fusion(bm25_results, vector_results)

        # Sort by RRF score and take top-k
        fused.sort(key=lambda x: x["rrf_score"], reverse=True)
        fused = fused[:k]

        # Build RetrievalResult objects
        results = []
        for item in fused:
            child = self._get_child_by_id(item["child_id"])
            parent = self.index.get_parent_for_child(item["child_id"]) if return_parents else None

            result = RetrievalResult(
                child_id=item["child_id"],
                parent_id=item.get("parent_id"),
                content=child.content if child else item.get("content", ""),
                parent_content=parent.content if parent else "",
                score=item.get("score", 0),
                rrf_score=item["rrf_score"],
                retriever="hybrid",
                metadata=item.get("metadata", {}),
            )
            results.append(result)

        logger.info(
            f"Hybrid search: '{query[:50]}...' → "
            f"BM25:{len(bm25_results)} + Vec:{len(vector_results)} → "
            f"RRF:{len(results)}"
        )
        return results

    def _rrf_fusion(self, bm25_results: List[dict], vector_results: List[dict]) -> List[dict]:
        """
        Fuse BM25 and vector search results using Reciprocal Rank Fusion.

        RRF(d) = Σ w_i / (k + rank_i(d))

        Where:
        - w_i is the weight for retriever i
        - k is the smoothing constant (typically 60)
        - rank_i(d) is the rank (1-indexed) of document d in retriever i's results
        """
        rrf_scores: dict = {}  # child_id → accumulated RRF score
        result_map: dict = {}  # child_id → result data

        # Process BM25 results
        for rank, result in enumerate(bm25_results, start=1):
            child_id = result["child_id"]
            rrf_scores[child_id] = self.bm25_weight / (self.rrf_k + rank)
            result_map[child_id] = {**result, "rrf_score": rrf_scores[child_id]}

        # Process vector results
        for rank, result in enumerate(vector_results, start=1):
            child_id = result["child_id"]
            score = self.vector_weight / (self.rrf_k + rank)
            if child_id in rrf_scores:
                rrf_scores[child_id] += score
                result_map[child_id]["rrf_score"] = rrf_scores[child_id]
            else:
                rrf_scores[child_id] = score
                result_map[child_id] = {**result, "rrf_score": score}

        # Attach final RRF scores
        fused = []
        for child_id, score in rrf_scores.items():
            item = dict(result_map[child_id])
            item["rrf_score"] = score
            fused.append(item)

        return fused

    def _get_child_by_id(self, child_id: str):
        """Find a child chunk by ID."""
        for child in self.index.child_chunks:
            if child.chunk_id == child_id:
                return child
        return None

    def retrieve_with_scores(self, query: str) -> List[Tuple[str, float]]:
        """
        Convenience method: return (parent_content, rrf_score) tuples.
        Useful as a drop-in for LangChain retrievers.
        """
        results = self.search(query)
        return [(r.parent_content or r.content, r.rrf_score) for r in results]
