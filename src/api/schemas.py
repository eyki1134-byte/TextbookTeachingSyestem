"""
Pydantic models for API request/response schemas.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


# ============================================================
# Request Models
# ============================================================

class ChatRequest(BaseModel):
    """Chat/completion request."""

    message: str = Field(..., description="User input message", min_length=1, max_length=10000)
    session_id: str = Field(default="default", description="Session ID for conversation continuity")
    user_id: str = Field(default="anonymous", description="User identifier")
    agent_type: Optional[str] = Field(
        default=None,
        description="Explicit agent override: lecturer, coder, or evaluator",
        pattern="^(lecturer|coder|evaluator)?$",
    )


class BatchChatRequest(BaseModel):
    """Batch chat request for evaluation purposes."""

    messages: List[ChatRequest] = Field(..., max_length=50)


class IndexRequest(BaseModel):
    """Request to build or rebuild the document index."""

    force_rebuild: bool = Field(default=False, description="Force rebuild even if index exists")


class EvaluateRequest(BaseModel):
    """Request to evaluate an agent response."""

    query: str = Field(..., description="Original user query")
    response: str = Field(..., description="Agent response to evaluate")
    agent_type: str = Field(default="lecturer", description="Agent that produced the response")
    source_docs: Optional[List[str]] = Field(default=None, description="Source documents for fact-checking")
    ground_truth: Optional[str] = Field(default=None, description="Ground truth answer")


# ============================================================
# Response Models
# ============================================================

class RetrievedDoc(BaseModel):
    """A retrieved document in the response."""

    rank: int
    content: str
    source: str
    relevance_score: float
    page: Optional[str] = None


class ChatResponse(BaseModel):
    """Single chat response."""

    success: bool = True
    message: str = Field(..., description="Agent's response content")
    agent_type: str = Field(..., description="Which agent handled the request")
    session_id: str
    retrieved_docs: List[Dict[str, Any]] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class DimensionScore(BaseModel):
    """Score for a single evaluation dimension."""

    dimension: str
    score: float
    max_score: float
    reasoning: str
    issues: List[str] = Field(default_factory=list)
    highlights: List[str] = Field(default_factory=list)


class EvalResponse(BaseModel):
    """Evaluation response."""

    success: bool = True
    overall_score: float
    normalized_score: float  # 0-5 scale
    dimension_scores: List[DimensionScore]
    summary: str
    recommendations: List[str]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IndexStatus(BaseModel):
    """Document index status."""

    indexed: bool
    num_child_chunks: int = 0
    num_parent_chunks: int = 0
    num_documents: int = 0
    embedding_dimension: int = 0


class UserProfile(BaseModel):
    """User learning profile."""

    user_id: str
    learning_topics: Dict[str, float] = Field(default_factory=dict)
    completed_exercises: int = 0
    error_count: int = 0
    last_active: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str = "1.0.0"
    redis_connected: bool = False
    index_loaded: bool = False
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
