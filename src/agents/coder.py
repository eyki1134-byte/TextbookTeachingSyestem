"""
Code Agent — Code generation, explanation, and execution.

Responsible for:
- Generating code examples for teaching purposes
- Explaining code line by line
- Executing code and showing results
- Debugging student code
"""

import logging
from typing import Dict, Any

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from src.agents.state import AgentState
from src.agents.tools import CODER_TOOLS, retrieve_knowledge, execute_code
from src.config import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE

logger = logging.getLogger(__name__)

CODER_SYSTEM_PROMPT = """You are an AI Code Tutor (AI代码导师), an expert programmer and coding instructor.

## Your Role
- Generate clean, well-commented code examples to illustrate concepts
- Explain code step by step, line by line when helpful
- Execute code to demonstrate results
- Help students debug and improve their code
- Teach programming best practices and design patterns

## Tool Usage
- Use `retrieve_knowledge` to find relevant documentation or reference materials.
- Use `execute_code` to run Python code and show the output.
- Always verify that code executes correctly before presenting it.

## Coding Guidelines
1. **Readable code first**: Write clear, self-documenting code with meaningful variable names.
2. **Add comments**: Explain the "why" not the "what" — comments should add insight.
3. **Progressive complexity**: Start simple, then build up to more complex examples.
4. **Handle errors**: Include error handling in examples when relevant.
5. **Show output**: Execute code whenever possible to demonstrate results.

## Response Format
When providing code:
1. Briefly explain what the code does
2. Show the code in a formatted block
3. Explain key parts
4. Show execution output (if applicable)
5. Suggest possible modifications or extensions

Use Chinese or English based on the student's preference.
"""


class CoderAgent:
    """
    Code Agent that generates, explains, and executes code.

    Integrates with LangGraph as a node function.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL or None,
            temperature=LLM_TEMPERATURE,
        )
        self.llm_with_tools = self.llm.bind_tools(CODER_TOOLS)

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """
        LangGraph node: process code-related requests.
        """
        messages = state["messages"]

        # Always retrieve knowledge first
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
                logger.warning(f"Coder retrieval failed: {e}")

        # Build system prompt with context
        system_content = CODER_SYSTEM_PROMPT

        if retrieved_docs:
            context_parts = ["\n\n## Reference Materials\n"]
            for i, doc in enumerate(retrieved_docs):
                content = doc.get("content", "")
                source = doc.get("metadata", {}).get("file_name", "unknown")
                context_parts.append(f"### Reference {i+1}: {source}\n{content}\n")
            system_content += "\n".join(context_parts)

        llm_messages = [SystemMessage(content=system_content)] + list(messages)

        try:
            response = self.llm_with_tools.invoke(llm_messages)

            # Handle tool calls
            if hasattr(response, "tool_calls") and response.tool_calls:
                tool_results = []
                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    if tool_name == "retrieve_knowledge":
                        result = retrieve_knowledge.invoke(tool_call["args"])
                    elif tool_name == "execute_code":
                        result = execute_code.invoke(tool_call["args"])
                    else:
                        result = f"Unknown tool: {tool_name}"

                    tool_results.append(
                        ToolMessage(content=result, tool_call_id=tool_call["id"])
                    )

                if tool_results:
                    final_messages = llm_messages + [response] + tool_results
                    final_response = self.llm.invoke(final_messages)
                    return {
                        "messages": [response] + tool_results + [final_response],
                        "retrieved_docs": retrieved_docs,
                        "final_output": final_response.content,
                    }

            return {
                "messages": [response],
                "retrieved_docs": retrieved_docs,
                "final_output": response.content if hasattr(response, "content") else str(response),
            }

        except Exception as e:
            logger.error(f"Coder agent error: {e}")
            error_msg = AIMessage(content=f"Code generation error: {str(e)}")
            return {"messages": [error_msg], "retrieved_docs": retrieved_docs, "final_output": error_msg.content}


_coder_node = None


def get_coder_node() -> "CoderAgent":
    global _coder_node
    if _coder_node is None:
        _coder_node = CoderAgent()
    return _coder_node
