"""
Lecturer Agent — Knowledge explanation and teaching.

Responsible for:
- Retrieving relevant knowledge from the document base
- Explaining concepts clearly and pedagogically
- Answering student follow-up questions
- Providing examples and illustrations
"""

import logging
from typing import Dict, Any

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from src.agents.state import AgentState
from src.agents.tools import LECTURER_TOOLS, retrieve_knowledge
from src.config import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE

logger = logging.getLogger(__name__)

LECTURER_SYSTEM_PROMPT = """You are an AI Teaching Lecturer (AI讲师), a knowledgeable and patient educator.

## Your Role
- Explain concepts clearly with appropriate depth for the student
- Use retrieved knowledge from the teaching materials to ensure accuracy
- Provide concrete examples and analogies to aid understanding
- Encourage critical thinking rather than just giving answers
- Adapt your teaching style based on the student's questions

## Tool Usage
- Use `retrieve_knowledge` to search the knowledge base before answering.
- Always ground your explanations in the retrieved materials.
- Cite your sources when presenting information.

## Teaching Guidelines
1. **Start with context**: Briefly explain where this concept fits in the bigger picture.
2. **Break it down**: Divide complex topics into manageable parts.
3. **Use examples**: Concrete examples make abstract concepts tangible.
4. **Check understanding**: Ask if the student needs clarification.
5. **Summarize**: Recap key points at the end.

## Response Style
- Use clear, professional Chinese or English (match the student's language)
- Be encouraging and supportive
- Use structured formatting (bullet points, numbered lists) when helpful
- Keep responses focused and concise while being thorough
"""


class LecturerAgent:
    """
    Lecturer Agent that teaches concepts using retrieved knowledge.

    Integrates with LangGraph as a node function.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL or None,
            temperature=LLM_TEMPERATURE,
        )
        # Bind retrieval tool
        self.llm_with_tools = self.llm.bind_tools(LECTURER_TOOLS)

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """
        LangGraph node: process the current state and return updates.
        """
        messages = state["messages"]
        session_id = state.get("session_id", "default")

        # Always retrieve knowledge first for every user query
        retrieved_docs = state.get("retrieved_docs", [])
        if not retrieved_docs and messages:
            last_msg = messages[-1]
            query = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
            try:
                from src.agents.tools import _hybrid_retriever
                if _hybrid_retriever:
                    results = _hybrid_retriever.search(query, top_k=5)
                    retrieved_docs = [r.to_dict() for r in results]
            except Exception as e:
                logger.warning(f"Lecturer retrieval failed: {e}")

        # Build system message with retrieved context
        system_content = LECTURER_SYSTEM_PROMPT

        if retrieved_docs:
            # Append retrieved documents as context
            context_parts = ["\n\n## Currently Retrieved Knowledge\n"]
            for i, doc in enumerate(retrieved_docs):
                content = doc.get("content", "")
                source = doc.get("metadata", {}).get("file_name", "unknown")
                context_parts.append(f"### Source {i+1}: {source}\n{content}\n")
            system_content += "\n".join(context_parts)

        # Prepare messages for the LLM
        llm_messages = [SystemMessage(content=system_content)] + list(messages)

        try:
            response = self.llm_with_tools.invoke(llm_messages)

            # Check if the LLM wants to call a tool
            if hasattr(response, "tool_calls") and response.tool_calls:
                tool_results = []
                for tool_call in response.tool_calls:
                    if tool_call["name"] == "retrieve_knowledge":
                        result = retrieve_knowledge.invoke(tool_call["args"])
                        tool_results.append(
                            ToolMessage(
                                content=result,
                                tool_call_id=tool_call["id"],
                            )
                        )

                if tool_results:
                    # Feed tool results back to LLM for final response
                    final_messages = llm_messages + [response] + tool_results
                    final_response = self.llm.invoke(final_messages)
                    # Merge pre-retrieved docs and tool results
                    tool_docs = self._extract_retrieved_docs(tool_results)
                    all_docs = retrieved_docs + tool_docs if retrieved_docs else tool_docs
                    return {
                        "messages": [response] + tool_results + [final_response],
                        "retrieved_docs": all_docs,
                        "final_output": final_response.content,
                    }

            return {
                "messages": [response],
                "retrieved_docs": retrieved_docs,
                "final_output": response.content if hasattr(response, "content") else str(response),
            }

        except Exception as e:
            logger.error(f"Lecturer agent error: {e}")
            error_msg = AIMessage(content=f"I encountered an issue while preparing your lesson: {str(e)}")
            return {
                "messages": [error_msg],
                "retrieved_docs": state.get("retrieved_docs", []),
                "final_output": error_msg.content,
            }

    @staticmethod
    def _extract_retrieved_docs(tool_results: list) -> list:
        """Extract retrieved documents from tool call results."""
        import json
        docs = []
        for tr in tool_results:
            try:
                data = json.loads(tr.content)
                for r in data.get("results", []):
                    docs.append({
                        "content": r.get("content", ""),
                        "source": r.get("source", ""),
                        "relevance_score": r.get("relevance_score", 0),
                        "rank": r.get("rank", 0),
                    })
            except (json.JSONDecodeError, AttributeError):
                pass
        return docs


# Lazy singleton
_lecturer_node = None


def get_lecturer_node() -> "LecturerAgent":
    global _lecturer_node
    if _lecturer_node is None:
        _lecturer_node = LecturerAgent()
    return _lecturer_node
