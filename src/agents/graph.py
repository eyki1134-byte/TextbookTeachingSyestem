"""
LangGraph orchestration — builds and manages the multi-agent graph.

Graph topology:
    START → Router → Lecturer / Coder / Evaluator → END

The Router classifies user intent and routes to the appropriate agent.
Each agent can call tools (retrieve_knowledge, execute_code) as needed.
"""

import logging
from typing import Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.agents.state import AgentState, create_initial_state
from src.agents.router import get_router
from src.agents.lecturer import get_lecturer_node
from src.agents.coder import get_coder_node
from src.agents.evaluator import get_evaluator_node
from src.agents.tools import set_tool_dependencies

logger = logging.getLogger(__name__)


class TeachingGraph:
    """
    Builds and manages the LangGraph multi-agent teaching system.

    Usage:
        graph = TeachingGraph(hybrid_retriever, memory_manager)
        result = graph.invoke("What is machine learning?", session_id="s1")
    """

    def __init__(
        self,
        hybrid_retriever=None,
        memory_manager=None,
        checkpointer=None,
    ):
        """
        Initialize the teaching graph.

        Args:
            hybrid_retriever: HybridRetriever instance for knowledge retrieval.
            memory_manager: MemoryManager instance for Redis memory.
            checkpointer: Optional LangGraph checkpointer for persistence.
        """
        # Inject dependencies into tools
        set_tool_dependencies(hybrid_retriever, memory_manager)

        self.hybrid_retriever = hybrid_retriever
        self.memory_manager = memory_manager

        # Build the graph
        self.checkpointer = checkpointer or MemorySaver()
        self.graph = self._build_graph()
        logger.info("TeachingGraph initialized")

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph StateGraph with agent nodes and routing."""

        # Create the graph builder
        builder = StateGraph(AgentState)

        # ---- Add agent nodes (lazy singletons) ----
        builder.add_node("lecturer", get_lecturer_node())
        builder.add_node("coder", get_coder_node())
        builder.add_node("evaluator", get_evaluator_node())

        # ---- Add edges ----
        # Router function for conditional routing
        _router = get_router()

        def route_by_intent(state: AgentState) -> str:
            """Conditional edge: route to the appropriate agent based on intent."""
            agent_type = _router(state)

            # Retrieve relevant documents before passing to the agent
            if self.hybrid_retriever and state.get("messages"):
                try:
                    last_msg = state["messages"][-1]
                    query = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
                    results = self.hybrid_retriever.search(query, top_k=5)
                    state["retrieved_docs"] = [r.to_dict() for r in results]
                except Exception as e:
                    logger.warning(f"Pre-retrieval failed: {e}")

            return agent_type

        # START → Router → Agent → END
        builder.add_conditional_edges(
            START,
            route_by_intent,
            {
                "lecturer": "lecturer",
                "coder": "coder",
                "evaluator": "evaluator",
            },
        )

        # All agents go to END after producing output
        builder.add_edge("lecturer", END)
        builder.add_edge("coder", END)
        builder.add_edge("evaluator", END)

        # Compile with checkpointer for conversation persistence
        compiled = builder.compile(checkpointer=self.checkpointer)
        return compiled

    def invoke(
        self,
        message: str,
        session_id: str = "default",
        user_id: str = "anonymous",
        agent_type: Optional[str] = None,
    ) -> dict:
        """
        Process a user message through the multi-agent graph.

        Args:
            message: User's input text.
            session_id: Session identifier for memory management.
            user_id: User identifier for long-term memory.
            agent_type: Optional explicit agent override (bypasses router).

        Returns:
            Dict with keys: final_output, agent_type, retrieved_docs, messages
        """
        from langchain_core.messages import HumanMessage

        # Create or load state
        state = create_initial_state(session_id=session_id, user_id=user_id)
        if agent_type:
            state["agent_type"] = agent_type

        # Load conversation history from memory if available
        if self.memory_manager:
            try:
                history = self.memory_manager.get_session_history(session_id)
                if history:
                    state["messages"] = history
            except Exception as e:
                logger.warning(f"Failed to load session history: {e}")

        # Add the user message
        state["messages"] = [HumanMessage(content=message)]

        # Run the graph
        config = {"configurable": {"thread_id": session_id}}
        result = self.graph.invoke(state, config)

        # Save conversation to memory
        if self.memory_manager:
            try:
                self.memory_manager.save_session_history(
                    session_id, result.get("messages", [])
                )
            except Exception as e:
                logger.warning(f"Failed to save session history: {e}")

        return {
            "final_output": result.get("final_output", ""),
            "agent_type": result.get("agent_type", "lecturer"),
            "retrieved_docs": result.get("retrieved_docs", []),
            "messages": result.get("messages", []),
            "session_id": session_id,
        }

    def stream(
        self,
        message: str,
        session_id: str = "default",
        user_id: str = "anonymous",
    ):
        """
        Stream the processing of a message through the graph.

        Yields state updates as they occur.
        """
        from langchain_core.messages import HumanMessage

        state = create_initial_state(session_id=session_id, user_id=user_id)
        state["messages"] = [HumanMessage(content=message)]

        config = {"configurable": {"thread_id": session_id}}

        for event in self.graph.stream(state, config):
            yield event

    def get_graph(self):
        """Return the compiled graph (useful for visualization)."""
        return self.graph


# ---- Global graph instance (created at initialization) ----
_graph_instance: Optional[TeachingGraph] = None


def get_graph(
    hybrid_retriever=None,
    memory_manager=None,
) -> TeachingGraph:
    """Get or create the global graph instance."""
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = TeachingGraph(
            hybrid_retriever=hybrid_retriever,
            memory_manager=memory_manager,
        )
    else:
        # Update retriever/memory on existing instance (they may be set after init)
        if hybrid_retriever is not None and _graph_instance.hybrid_retriever is None:
            _graph_instance.hybrid_retriever = hybrid_retriever
            set_tool_dependencies(hybrid_retriever, memory_manager or _graph_instance.memory_manager)
        if memory_manager is not None and _graph_instance.memory_manager is None:
            _graph_instance.memory_manager = memory_manager
            set_tool_dependencies(_graph_instance.hybrid_retriever or hybrid_retriever, memory_manager)
    return _graph_instance


def reset_graph():
    """Reset the global graph instance."""
    global _graph_instance
    _graph_instance = None
