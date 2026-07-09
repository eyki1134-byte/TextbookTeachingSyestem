"""
FastAPI middleware: logging, rate limiting, and dependency injection.

Provides singleton instances of core components for use in routes.
"""

import logging
import time
from typing import Optional

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from src.retrieval.embeddings import EmbeddingProvider
from src.retrieval.hybrid_retriever import HybridRetriever
from src.document.indexer import DocumentIndex
from src.memory.memory_manager import MemoryManager
from src.judge.llm_judge import LLMJudge
from src.agents.graph import TeachingGraph, get_graph as _get_graph
from src.config import INDEX_DIR, DEBUG

logger = logging.getLogger(__name__)

# ---- Global singletons ----
_retriever: Optional[HybridRetriever] = None
_memory_manager: Optional[MemoryManager] = None
_judge: Optional[LLMJudge] = None
_embedding_provider: Optional[EmbeddingProvider] = None


def init_components():
    """
    Initialize all singleton components.

    Called once at application startup.
    """
    global _retriever, _memory_manager, _judge, _embedding_provider

    # Embedding provider
    _embedding_provider = EmbeddingProvider()
    logger.info("EmbeddingProvider initialized")

    # Try to load existing index
    index = DocumentIndex.load(INDEX_DIR)
    if index:
        _retriever = HybridRetriever(index, _embedding_provider)
        logger.info(f"Loaded existing index with {len(index.child_chunks)} chunks")
    else:
        logger.warning("No existing index found. Use POST /api/v1/index/build to create one.")

    # Memory manager
    _memory_manager = MemoryManager()
    if _memory_manager.is_available:
        logger.info("MemoryManager (Redis) connected")
    else:
        logger.warning("Redis not available — memory disabled")

    # LLM Judge
    _judge = LLMJudge()
    logger.info("LLMJudge initialized")


def get_retriever() -> Optional[HybridRetriever]:
    """Get the hybrid retriever singleton."""
    return _retriever


def update_retriever(retriever: HybridRetriever):
    """Update the global retriever (e.g., after rebuilding index)."""
    global _retriever
    _retriever = retriever
    # Also update the graph's retriever
    from src.agents.tools import set_tool_dependencies
    set_tool_dependencies(retriever, _memory_manager)


def get_memory_manager() -> MemoryManager:
    """Get the memory manager singleton (creates fallback if needed)."""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager()
    return _memory_manager


def get_judge() -> LLMJudge:
    """Get the LLM judge singleton."""
    global _judge
    if _judge is None:
        _judge = LLMJudge()
    return _judge


def get_graph() -> TeachingGraph:
    """Get or create the LangGraph teaching graph."""
    return _get_graph(
        hybrid_retriever=_retriever,
        memory_manager=_memory_manager,
    )


class LoggingMiddleware(BaseHTTPMiddleware):
    """Log request/response details."""

    async def dispatch(self, request: Request, call_next):
        start_time = time.time()

        response = await call_next(request)

        elapsed = time.time() - start_time
        logger.info(
            f"{request.method} {request.url.path} → "
            f"{response.status_code} ({elapsed:.3f}s)"
        )

        return response
