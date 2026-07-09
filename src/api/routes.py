"""
FastAPI route definitions for the RAG Multi-Agent Teaching System.

Endpoints:
- POST /chat          — Chat with the teaching system
- POST /evaluate      — Evaluate an agent response
- POST /index/build   — Build/rebuild document index
- GET  /index/status  — Get index status
- GET  /user/{id}     — Get user profile
- GET  /health        — Health check
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    EvaluateRequest,
    EvalResponse,
    IndexRequest,
    IndexStatus,
    UserProfile,
    HealthResponse,
    DimensionScore,
)
from src.api.middleware import get_retriever, get_judge, get_memory_manager, get_graph

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["teaching-system"])


# ============================================================
# Chat Endpoint
# ============================================================

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Send a message to the teaching system.

    The system will automatically route to the appropriate agent
    (Lecturer, Coder, or Evaluator) based on the message content.
    """
    try:
        graph = get_graph()
        result = graph.invoke(
            message=request.message,
            session_id=request.session_id,
            user_id=request.user_id,
            agent_type=request.agent_type,
        )

        return ChatResponse(
            success=True,
            message=result["final_output"],
            agent_type=result["agent_type"],
            session_id=request.session_id,
            retrieved_docs=result.get("retrieved_docs", []),
        )

    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")


# ============================================================
# Evaluation Endpoint
# ============================================================

@router.post("/evaluate", response_model=EvalResponse)
async def evaluate(request: EvaluateRequest) -> EvalResponse:
    """
    Evaluate an agent's response using the LLM-Judge.

    Returns scores across multiple dimensions and recommendations.
    """
    try:
        judge = get_judge()

        report = judge.evaluate(
            query=request.query,
            response=request.response,
            agent_type=request.agent_type,
            source_docs=request.source_docs,
            ground_truth=request.ground_truth,
        )

        report_dict = report.to_dict()

        return EvalResponse(
            success=True,
            overall_score=report_dict["overall_score"],
            normalized_score=report_dict["normalized_score"],
            dimension_scores=[
                DimensionScore(**ds) for ds in report_dict["dimension_scores"]
            ],
            summary=report_dict["summary"],
            recommendations=report_dict["recommendations"],
            metadata=report_dict["metadata"],
        )

    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


# ============================================================
# Index Management Endpoints
# ============================================================

@router.post("/index/build", response_model=IndexStatus)
async def build_index(request: IndexRequest) -> IndexStatus:
    """
    Build or rebuild the document index.

    Processes all documents in the data directory, creates chunks,
    and builds FAISS + BM25 indexes.
    """
    try:
        from src.document.loader import DocumentLoader
        from src.document.chunker import ParentChildChunker
        from src.document.indexer import DocumentIndex
        from src.retrieval.embeddings import EmbeddingProvider
        from src.config import (
            DATA_DIR,
            INDEX_DIR,
            PARENT_CHUNK_SIZE,
            PARENT_CHUNK_OVERLAP,
            CHILD_CHUNK_SIZE,
            CHILD_CHUNK_OVERLAP,
        )

        # Check if index exists (skip unless forced)
        if not request.force_rebuild:
            existing = DocumentIndex.load(INDEX_DIR)
            if existing:
                return IndexStatus(
                    indexed=True,
                    num_child_chunks=len(existing.child_chunks),
                    num_parent_chunks=len(existing.parent_chunks),
                    num_documents=len(set(
                        c.metadata.get("source", "") for c in existing.child_chunks
                    )),
                    embedding_dimension=existing.embeddings_matrix.shape[1]
                    if existing.embeddings_matrix is not None else 0,
                )

        # Load documents
        loader = DocumentLoader(DATA_DIR)
        documents = loader.load_all()

        if not documents:
            raise HTTPException(status_code=400, detail="No documents found in data directory")

        # Chunk
        chunker = ParentChildChunker(
            parent_chunk_size=PARENT_CHUNK_SIZE,
            parent_chunk_overlap=PARENT_CHUNK_OVERLAP,
            child_chunk_size=CHILD_CHUNK_SIZE,
            child_chunk_overlap=CHILD_CHUNK_OVERLAP,
        )
        parents, children = chunker.chunk_documents(documents)

        # Build index
        embedding_provider = EmbeddingProvider()
        index = DocumentIndex(INDEX_DIR)
        index.build(parents, children, embedding_provider.embed_documents)
        index.save()

        # Update global retriever
        from src.api.middleware import update_retriever
        retriever = get_retriever()
        from src.retrieval.hybrid_retriever import HybridRetriever
        new_retriever = HybridRetriever(index, embedding_provider)
        update_retriever(new_retriever)

        return IndexStatus(
            indexed=True,
            num_child_chunks=len(children),
            num_parent_chunks=len(parents),
            num_documents=len(documents),
            embedding_dimension=index.embeddings_matrix.shape[1]
            if index.embeddings_matrix is not None else 0,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Index build error: {e}")
        raise HTTPException(status_code=500, detail=f"Index build failed: {str(e)}")


@router.get("/index/status", response_model=IndexStatus)
async def get_index_status() -> IndexStatus:
    """Get the current status of the document index."""
    try:
        from src.document.indexer import DocumentIndex
        from src.config import INDEX_DIR

        index = DocumentIndex.load(INDEX_DIR)

        if index and index.child_chunks:
            return IndexStatus(
                indexed=True,
                num_child_chunks=len(index.child_chunks),
                num_parent_chunks=len(index.parent_chunks),
                num_documents=len(set(
                    c.metadata.get("source", "") for c in index.child_chunks
                )),
                embedding_dimension=index.embeddings_matrix.shape[1]
                if index.embeddings_matrix is not None else 0,
            )
        else:
            return IndexStatus(indexed=False)

    except Exception as e:
        logger.error(f"Index status error: {e}")
        return IndexStatus(indexed=False)


# ============================================================
# User Profile Endpoint
# ============================================================

@router.get("/user/{user_id}", response_model=UserProfile)
async def get_user_profile(user_id: str) -> UserProfile:
    """Get a user's learning profile."""
    try:
        memory = get_memory_manager()
        profile = memory.get_user_profile(user_id)

        return UserProfile(
            user_id=user_id,
            learning_topics=profile.get("learning_topics", {}),
            completed_exercises=len(profile.get("completed_exercises", [])),
            error_count=len(profile.get("error_log", [])),
            last_active=profile.get("updated_at"),
        )
    except Exception as e:
        logger.error(f"User profile error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get user profile: {str(e)}")


# ============================================================
# Health Check
# ============================================================

@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    try:
        from src.document.indexer import DocumentIndex
        from src.config import INDEX_DIR

        memory = get_memory_manager()
        index = DocumentIndex.load(INDEX_DIR)

        return HealthResponse(
            status="ok",
            redis_connected=memory.is_available,
            index_loaded=index is not None and index.child_chunks,
        )
    except Exception as e:
        return HealthResponse(
            status="degraded",
            redis_connected=False,
            index_loaded=False,
        )
