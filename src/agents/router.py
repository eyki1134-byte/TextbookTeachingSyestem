"""
Router — Intent classification and agent dispatch.

Analyzes the user's message to determine which agent should handle it:
- Lecturer: concept explanations, theory questions, general learning
- Coder: code generation, debugging, execution requests
- Evaluator: exercise generation, answer evaluation, quiz requests
"""

import logging
import json
from typing import Dict, Any, Literal

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from src.config import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL

logger = logging.getLogger(__name__)

AgentType = Literal["lecturer", "coder", "evaluator"]

ROUTER_SYSTEM_PROMPT = """You are an intent classifier for an intelligent teaching system.
Analyze the user's message and determine which agent should handle it.

## Agent Types

1. **lecturer** (AI讲师) — Knowledge explanation and teaching
   - Explaining concepts, theories, or ideas
   - Answering "what is", "how does", "why" questions
   - General learning and study guidance
   - Discussing topics and providing examples

2. **coder** (AI代码导师) — Code generation, explanation, and execution
   - Writing code examples or solutions
   - Explaining how code works
   - Debugging or fixing code
   - Running/executing code
   - Programming-related questions

3. **evaluator** (AI测评导师) — Exercise generation and assessment
   - Creating quizzes, tests, or exercises
   - Grading or evaluating answers
   - Checking homework
   - Practice problems and assessments
   - "test me", "quiz me", "give me exercises"

## Output Format
Output ONLY a JSON object with the agent type and reasoning:
{"agent_type": "<type>", "reasoning": "<brief reason>"}
"""


class Router:
    """
    Intent router that classifies user messages and returns the appropriate agent.

    Used as a conditional edge function in the LangGraph graph.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL or None,
            temperature=0.0,  # Deterministic routing
        )

    def classify(self, message: str) -> AgentType:
        """
        Classify a user message into an agent type.

        Args:
            message: The user's input text.

        Returns:
            One of: "lecturer", "coder", "evaluator"
        """
        try:
            response = self.llm.invoke([
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=message),
            ])

            content = response.content
            parsed = self._parse_response(content)

            agent_type = parsed.get("agent_type", "lecturer")
            logger.info(f"Router: '{message[:50]}...' → {agent_type}")
            return agent_type

        except Exception as e:
            logger.error(f"Router classification failed: {e}, defaulting to lecturer")
            return "lecturer"

    @staticmethod
    def _parse_response(content: str) -> dict:
        """Parse LLM routing response."""
        try:
            # Try direct JSON
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from text
        import re
        match = re.search(r'\{[^}]+\}', content)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Keyword fallback
        content_lower = content.lower()
        if any(kw in content_lower for kw in ["coder", "code", "programming", "debug"]):
            return {"agent_type": "coder"}
        if any(kw in content_lower for kw in ["evaluat", "quiz", "test", "exercise", "grade"]):
            return {"agent_type": "evaluator"}

        return {"agent_type": "lecturer"}

    def __call__(self, state: Dict[str, Any]) -> AgentType:
        """
        LangGraph conditional edge function.

        Called after each user message to determine the next agent.

        Args:
            state: Current AgentState.

        Returns:
            Agent type string for conditional routing.
        """
        messages = state.get("messages", [])
        if not messages:
            return "lecturer"

        # Get the last human message
        last_message = messages[-1]
        if hasattr(last_message, "content"):
            content = last_message.content
        else:
            content = str(last_message)

        # Also check if agent_type was explicitly set
        if state.get("agent_type"):
            return state["agent_type"]

        return self.classify(content)


# Lazy singleton — avoids requiring API key at import time
_router_instance = None


def get_router() -> Router:
    """Get or create the global router instance."""
    global _router_instance
    if _router_instance is None:
        _router_instance = Router()
    return _router_instance
