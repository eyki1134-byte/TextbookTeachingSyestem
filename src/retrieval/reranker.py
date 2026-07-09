"""
Reranker module: re-rank retrieval results using LLM or cross-encoder.

Two strategies:
1. LLM-based reranking: Ask the LLM to score document relevance to the query.
2. Cross-Encoder reranking: Use a cross-encoder model (e.g., bge-reranker).

LLM Rerank is used by default for better multilingual and domain-specific ranking.
"""

import logging
from typing import List, Optional
import json

from src.retrieval.hybrid_retriever import RetrievalResult
from src.config import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_PROVIDER

logger = logging.getLogger(__name__)


class Reranker:
    """
    Re-ranks retrieval results to improve precision at top-k.

    Supports:
    - LLM-based pointwise scoring
    - Cross-encoder models (optional)
    """

    def __init__(self, strategy: str = "llm"):
        """
        Args:
            strategy: "llm" or "cross-encoder"
        """
        self.strategy = strategy
        self._model = None
        if strategy == "cross-encoder":
            self._load_cross_encoder()

    def _load_cross_encoder(self):
        """Load a cross-encoder model."""
        try:
            from sentence_transformers import CrossEncoder
            # Default to a multilingual cross-encoder
            self._model = CrossEncoder("BAAI/bge-reranker-base")
            logger.info("Loaded cross-encoder reranker")
        except ImportError:
            logger.warning(
                "sentence-transformers not available for cross-encoder. "
                "Falling back to LLM reranker."
            )
            self.strategy = "llm"
        except Exception as e:
            logger.warning(f"Failed to load cross-encoder: {e}. Falling back to LLM.")
            self.strategy = "llm"

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = None,
    ) -> List[RetrievalResult]:
        """
        Re-rank retrieval results.

        Args:
            query: The original search query.
            results: List of RetrievalResult from hybrid search.
            top_k: Number of results to return after reranking.

        Returns:
            Re-ranked list of RetrievalResult with updated scores.
        """
        if not results:
            return []

        if self.strategy == "llm":
            ranked = self._llm_rerank(query, results)
        elif self.strategy == "cross-encoder":
            ranked = self._cross_encoder_rerank(query, results)
        else:
            ranked = results

        if top_k:
            ranked = ranked[:top_k]

        return ranked

    def _llm_rerank(
        self, query: str, results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """
        Use LLM to score each document's relevance to the query.

        The LLM is prompted to assign a relevance score (1-10) to each document.
        """
        from openai import OpenAI

        client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL or None)

        # Prepare documents for scoring
        docs_text = ""
        for i, result in enumerate(results):
            content = result.parent_content or result.content
            docs_text += (
                f"Document {i + 1}:\n"
                f"Source: {result.metadata.get('file_name', 'unknown')}\n"
                f"Content: {content[:500]}...\n\n"
            )

        prompt = f"""You are a document relevance evaluator. Score each document's relevance
to the user query on a scale of 1-10 (10 = highly relevant, directly answers the query).

User Query: {query}

{docs_text}

For each document, output a JSON object with the document index and relevance score.
Output format: {{"scores": [{{"index": 1, "score": 8, "reason": "..."}}, ...]}}
Only output the JSON, no other text."""

        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            content = response.choices[0].message.content

            # Parse JSON
            parsed = self._parse_llm_scores(content)
            if parsed:
                # Update scores
                score_map = {item["index"]: item["score"] for item in parsed}
                for i, result in enumerate(results):
                    if (i + 1) in score_map:
                        result.score = float(score_map[i + 1]) / 10.0  # Normalize to 0-1

                # Re-sort by new score
                results.sort(key=lambda x: x.score, reverse=True)

        except Exception as e:
            logger.error(f"LLM rerank failed: {e}, returning original order")

        return results

    @staticmethod
    def _parse_llm_scores(text: str) -> Optional[List[dict]]:
        """Parse LLM response for relevance scores."""
        try:
            # Try direct JSON parse
            data = json.loads(text)
            return data.get("scores", [])
        except json.JSONDecodeError:
            # Try to extract JSON from text
            import re
            match = re.search(r'\{.*"scores".*\}', text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                    return data.get("scores", [])
                except json.JSONDecodeError:
                    pass
        return None

    def _cross_encoder_rerank(
        self, query: str, results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """Use cross-encoder model to score (query, document) pairs."""
        if self._model is None:
            return results

        try:
            pairs = []
            for r in results:
                content = r.parent_content or r.content
                pairs.append([query, content])

            scores = self._model.predict(pairs)

            for i, score in enumerate(scores):
                results[i].score = float(score)

            results.sort(key=lambda x: x.score, reverse=True)
            logger.info(f"Cross-encoder reranked {len(results)} documents")

        except Exception as e:
            logger.error(f"Cross-encoder rerank failed: {e}")

        return results
