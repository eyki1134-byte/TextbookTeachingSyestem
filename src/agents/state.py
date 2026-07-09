"""
LangGraph agent state definitions.

Defines the shared state schema used across all agents in the graph.
"""

from typing import TypedDict, List, Annotated, Optional, Any, Dict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """
    Shared state across the multi-agent LangGraph.

    Attributes:
        messages: Conversation history (auto-merged via add_messages reducer).
        retrieved_docs: Documents retrieved from the knowledge base.
        agent_type: Current active agent type (lecturer/coder/evaluator).
        session_id: Unique session identifier for memory.
        user_id: User identifier for long-term memory.
        tool_calls: Pending tool call results.
        final_output: Final agent output to return to user.
        context: Additional context/metadata for the current turn.
    """

    messages: Annotated[List[BaseMessage], add_messages]
    retrieved_docs: List[Dict[str, Any]]
    agent_type: str  # "lecturer" | "coder" | "evaluator"
    session_id: str
    user_id: str
    tool_calls: List[Dict[str, Any]]
    final_output: str
    context: Dict[str, Any]


# Initial state factory
def create_initial_state(
    session_id: str = "default",
    user_id: str = "anonymous",
) -> AgentState:
    """Create a fresh agent state with defaults."""
    return {
        "messages": [],
        "retrieved_docs": [],
        "agent_type": "lecturer",
        "session_id": session_id,
        "user_id": user_id,
        "tool_calls": [],
        "final_output": "",
        "context": {},
    }
