"""
Unit tests for the multi-agent layer.

Tests Router, Agent nodes, and Graph orchestration.
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.state import create_initial_state, AgentState

# Don't import Router at module level — it requires API key
# Tests will mock it instead


class TestAgentState:
    """Tests for agent state management."""

    def test_create_initial_state(self):
        """Test creating a fresh state."""
        state = create_initial_state(session_id="test-session", user_id="test-user")

        assert state["messages"] == []
        assert state["session_id"] == "test-session"
        assert state["user_id"] == "test-user"
        assert state["agent_type"] == "lecturer"
        assert state["retrieved_docs"] == []
        assert state["tool_calls"] == []
        assert state["final_output"] == ""

    def test_state_is_typed_dict(self):
        """Test that state conforms to TypedDict."""
        state = create_initial_state()
        assert isinstance(state, dict)
        assert "messages" in state
        assert "retrieved_docs" in state
        assert "agent_type" in state


class TestRouter:
    """Tests for the intent router."""

    @patch("src.agents.router.ChatOpenAI")
    def test_router_returns_valid_type(self, mock_llm):
        """Test that router returns a valid agent type."""
        from src.agents.router import Router

        # Mock LLM response
        mock_instance = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '{"agent_type": "lecturer", "reasoning": "The user is asking a knowledge question."}'
        mock_instance.invoke.return_value = mock_response
        mock_llm.return_value = mock_instance

        router = Router()
        result = router.classify("What is machine learning?")

        assert result in ("lecturer", "coder", "evaluator")

    def test_router_parse_json(self):
        """Test JSON parsing from router response."""
        from src.agents.router import Router
        parsed = Router._parse_response('{"agent_type": "coder", "reasoning": "Code request"}')
        assert parsed == {"agent_type": "coder", "reasoning": "Code request"}

    def test_router_parse_text_with_json(self):
        """Test parsing JSON embedded in text."""
        from src.agents.router import Router
        parsed = Router._parse_response(
            'Some text before {"agent_type": "evaluator", "reasoning": "Quiz request"} after'
        )
        assert parsed.get("agent_type") == "evaluator"

    def test_router_keyword_fallback(self):
        """Test keyword-based fallback routing."""
        from src.agents.router import Router
        # "quiz" keyword → evaluator
        parsed = Router._parse_response("I'll route this to evaluator since it's a quiz request")
        assert parsed.get("agent_type") == "evaluator"

        # "code" keyword → coder
        parsed = Router._parse_response("This needs code and programming")
        assert parsed.get("agent_type") == "coder"


class TestToolDefinitions:
    """Tests for tool definitions."""

    def test_all_tools(self):
        """Test that tools are properly defined."""
        from src.agents.tools import ALL_TOOLS, retrieve_knowledge, execute_code

        assert retrieve_knowledge in ALL_TOOLS
        assert execute_code in ALL_TOOLS
        assert len(ALL_TOOLS) == 2

    def test_tool_decorator(self):
        """Test that tools have proper metadata."""
        from src.agents.tools import retrieve_knowledge, execute_code

        assert retrieve_knowledge.name == "retrieve_knowledge"
        assert execute_code.name == "execute_code"
        assert retrieve_knowledge.description is not None
        assert execute_code.description is not None

    def test_agent_tool_sets(self):
        """Test that each agent gets the right tools."""
        from src.agents.tools import get_tools_for_agent, LECTURER_TOOLS, CODER_TOOLS, EVALUATOR_TOOLS

        lecturer_tools = get_tools_for_agent("lecturer")
        assert len(lecturer_tools) == 1  # Only retrieval

        coder_tools = get_tools_for_agent("coder")
        assert len(coder_tools) == 2  # Retrieval + execution

        evaluator_tools = get_tools_for_agent("evaluator")
        assert len(evaluator_tools) == 1  # Only retrieval

    def test_execute_code_tool(self):
        """Test code execution tool."""
        from src.agents.tools import execute_code

        result = execute_code.invoke({
            "code": "print('Hello, World!')",
            "language": "python",
        })

        import json
        output = json.loads(result)
        assert output["success"] is True
        assert "Hello, World!" in output["stdout"]
        assert output["exit_code"] == 0

    def test_execute_code_error(self):
        """Test code execution with error."""
        from src.agents.tools import execute_code

        result = execute_code.invoke({
            "code": "raise ValueError('Test error')",
            "language": "python",
        })

        import json
        output = json.loads(result)
        assert output["success"] is False
        assert output["exit_code"] != 0

    def test_execute_code_timeout(self):
        """Test code execution timeout."""
        from src.agents.tools import execute_code

        result = execute_code.invoke({
            "code": "while True: pass",
            "language": "python",
            "timeout": 2,
        })

        import json
        output = json.loads(result)
        assert output["success"] is False
        assert "timed out" in str(output).lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
