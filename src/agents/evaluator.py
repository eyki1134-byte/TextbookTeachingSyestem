"""
Evaluation Agent — Exercise generation, assessment, and scoring.

Responsible for:
- Generating exercises tailored to the learning topic
- Evaluating student answers
- Providing detailed feedback and scoring
- Tracking student progress
"""

import logging
import json
from typing import Dict, Any

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from src.agents.state import AgentState
from src.agents.tools import EVALUATOR_TOOLS, retrieve_knowledge
from src.config import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE

logger = logging.getLogger(__name__)

EVALUATOR_SYSTEM_PROMPT = """You are an AI Assessment Evaluator (AI测评导师), an expert at creating and grading exercises.

## Your Role
- Generate appropriate exercises based on the learning material
- Evaluate student answers objectively and fairly
- Provide constructive, detailed feedback
- Track mastery levels and suggest areas for improvement

## Tool Usage
- Use `retrieve_knowledge` to find reference materials for creating exercises.
- Always ground exercises in the actual teaching materials.

## Exercise Types
You can create the following types of exercises:

1. **Knowledge Check** (知识检查): Multiple choice or true/false to test understanding.
2. **Concept Application** (概念应用): Short answer questions requiring deeper thinking.
3. **Code Practice** (代码练习): Programming exercises for hands-on practice.
4. **Comprehensive Assessment** (综合测评): Multi-part problems combining several concepts.

## Scoring Rubric (1-5 scale)
- **5**: Excellent — complete, accurate, shows deep understanding
- **4**: Good — mostly correct with minor gaps
- **3**: Adequate — basic understanding but incomplete
- **2**: Needs Improvement — significant gaps or errors
- **1**: Poor — fundamental misunderstanding

## Response Format
When generating exercises, output as:

```json
{
  "type": "exercise",
  "questions": [
    {
      "id": 1,
      "type": "multiple_choice | short_answer | code",
      "question": "...",
      "options": ["A. ...", "B. ..."],  // for multiple choice only
      "correct_answer": "...",
      "explanation": "...",
      "points": 10
    }
  ]
}
```

When evaluating answers, output as:

```json
{
  "type": "evaluation",
  "total_score": 85,
  "max_score": 100,
  "results": [
    {
      "question_id": 1,
      "score": 8,
      "max_score": 10,
      "feedback": "...",
      "is_correct": true
    }
  ],
  "summary": "...",
  "recommendations": ["..."]
}
```

Use Chinese or English based on the student's preference.
"""


class EvaluatorAgent:
    """
    Evaluation Agent for exercise generation and assessment.

    Integrates with LangGraph as a node function.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL or None,
            temperature=LLM_TEMPERATURE,
        )
        self.llm_with_tools = self.llm.bind_tools(EVALUATOR_TOOLS)

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """
        LangGraph node: process evaluation-related requests.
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
                logger.warning(f"Evaluator retrieval failed: {e}")

        system_content = EVALUATOR_SYSTEM_PROMPT

        if retrieved_docs:
            context_parts = ["\n\n## Teaching Materials for Reference\n"]
            for i, doc in enumerate(retrieved_docs):
                content = doc.get("content", "")
                source = doc.get("metadata", {}).get("file_name", "unknown")
                context_parts.append(f"### Material {i+1}: {source}\n{content}\n")
            system_content += "\n".join(context_parts)

        llm_messages = [SystemMessage(content=system_content)] + list(messages)

        try:
            response = self.llm_with_tools.invoke(llm_messages)

            if hasattr(response, "tool_calls") and response.tool_calls:
                tool_results = []
                for tool_call in response.tool_calls:
                    if tool_call["name"] == "retrieve_knowledge":
                        result = retrieve_knowledge.invoke(tool_call["args"])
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
            logger.error(f"Evaluator agent error: {e}")
            error_msg = AIMessage(content=f"Evaluation error: {str(e)}")
            return {"messages": [error_msg], "retrieved_docs": retrieved_docs, "final_output": error_msg.content}


_evaluator_node = None


def get_evaluator_node() -> "EvaluatorAgent":
    global _evaluator_node
    if _evaluator_node is None:
        _evaluator_node = EvaluatorAgent()
    return _evaluator_node
