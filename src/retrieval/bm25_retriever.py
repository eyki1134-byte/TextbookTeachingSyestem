"""
BM25 sparse retriever.

Uses the rank_bm25 library for keyword-based retrieval.
Operates on the tokenized corpus stored in DocumentIndex.
"""

import logging
from typing import List, Tuple
import numpy as np

from src.document.indexer import DocumentIndex
from src.config import BM25_TOP_K

logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    BM25 (Best Match 25) sparse retriever.

    BM25 excels at exact keyword matching and works well for
    technical terms, code keywords, and named entities.
    """

    def __init__(self, index: DocumentIndex, top_k: int = BM25_TOP_K):
        self.index = index
        self.top_k = top_k
        self._bm25 = None
        self._build_model()

    def _build_model(self):
        """Build the BM25 model from the tokenized corpus."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("rank-bm25 is required. Install: pip install rank-bm25")

        if not self.index.bm25_corpus:
            logger.warning("BM25 corpus is empty. Load or build an index first.")
            self._bm25 = None
            return

        self._bm25 = BM25Okapi(self.index.bm25_corpus)
        logger.info(f"BM25 model built with {len(self.index.bm25_corpus)} docs")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize query text using the same logic as the indexer."""
        import re
        has_cjk = bool(re.search(r'[一-鿿]', text))

        if has_cjk:
            tokens = []
            for char in text:
                if re.match(r'[一-鿿]', char):
                    tokens.append(char)
                elif char.isalnum():
                    if tokens and tokens[-1].isalnum() and not re.match(r'[一-鿿]', tokens[-1]):
                        tokens[-1] += char.lower()
                    else:
                        tokens.append(char.lower())
            return [t for t in tokens if t.strip()]
        else:
            return re.findall(r'\w+', text.lower())

    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[int, float]]:
        """
        Retrieve top-k child chunk indices with BM25 scores.

        Args:
            query: Search query string.
            top_k: Number of results (defaults to self.top_k).

        Returns:
            List of (child_chunk_index, bm25_score) tuples, sorted by score desc.
        """
        if self._bm25 is None:
            logger.warning("BM25 model not initialized")
            return []

        k = top_k or self.top_k
        tokenized_query = self._tokenize(query)

        if not tokenized_query:
            return []

        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices
        if k >= len(scores):
            top_indices = np.argsort(scores)[::-1]
        else:
            top_indices = np.argpartition(scores, -k)[-k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]
        return results[:k]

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
                "retriever": "bm25",
                "metadata": child.metadata,
            })

        return formatted
