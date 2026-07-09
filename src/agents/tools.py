"""
Tool definitions for multi-agent tool calling.

Provides tools for:
1. Knowledge Retrieval: Hybrid search over the indexed knowledge base.
2. Code Execution: Safe execution of Python code in a sandboxed subprocess.
"""

import logging
import subprocess
import tempfile
import os
import json
from typing import Optional, List
from langchain_core.tools import tool

from src.config import CODE_EXEC_TIMEOUT

logger = logging.getLogger(__name__)

# ---- Global references (set during graph initialization) ----
_hybrid_retriever = None
_memory_manager = None


def set_tool_dependencies(hybrid_retriever, memory_manager=None):
    """Inject dependencies needed by tools (called during graph setup)."""
    global _hybrid_retriever, _memory_manager
    _hybrid_retriever = hybrid_retriever
    _memory_manager = memory_manager


# ============================================================
# Knowledge Retrieval Tool
# ============================================================

@tool
def retrieve_knowledge(
    query: str,
    top_k: int = 5,
    topic_filter: Optional[str] = None,
) -> str:
    """
    Search the teaching knowledge base for relevant documents.

    Use this tool when you need to find information about a topic to:
    - Explain a concept to a student
    - Find examples or references
    - Look up definitions or technical details

    Args:
        query: The search query (keywords or question).
        top_k: Number of results to return (default 5).
        topic_filter: Optional topic to filter results (e.g., "Python", "Machine Learning").

    Returns:
        Formatted JSON string with retrieved documents including content and source info.
    """
    global _hybrid_retriever
    if _hybrid_retriever is None:
        return json.dumps({"error": "Retriever not initialized"}, ensure_ascii=False)

    try:
        results = _hybrid_retriever.search(query, top_k=top_k)

        # Apply topic filter if provided
        if topic_filter:
            results = [
                r for r in results
                if topic_filter.lower() in (r.parent_content or r.content).lower()
            ]

        if not results:
            return json.dumps({
                "query": query,
                "results": [],
                "message": "No relevant documents found."
            }, ensure_ascii=False)

        formatted_results = []
        for i, r in enumerate(results):
            formatted_results.append({
                "rank": i + 1,
                "content": r.parent_content or r.content,
                "source": r.metadata.get("file_name", "unknown"),
                "page": r.metadata.get("page", "N/A"),
                "relevance_score": round(r.rrf_score, 4),
            })

        output = {
            "query": query,
            "total_results": len(formatted_results),
            "results": formatted_results,
        }

        logger.info(f"Retrieval tool: '{query[:50]}...' → {len(results)} results")
        return json.dumps(output, ensure_ascii=False, indent=2)

    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# Code Execution Tool
# ============================================================

@tool
def execute_code(
    code: str,
    language: str = "python",
    timeout: int = CODE_EXEC_TIMEOUT,
) -> str:
    """
    Execute code in a sandboxed environment and return the output.

    Supports Python code execution. The code runs in an isolated
    temporary directory with a time limit.

    Args:
        code: The source code to execute.
        language: Programming language (currently only "python").
        timeout: Maximum execution time in seconds (default 30).

    Returns:
        JSON string with stdout, stderr, exit_code, and execution time.
    """
    if language != "python":
        return json.dumps({
            "error": f"Unsupported language: {language}. Only Python is supported."
        })

    import time
    start_time = time.time()

    # Create a temporary directory for execution
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = os.path.join(tmpdir, "script.py")

        try:
            # Write code to temp file
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(code)

            # Execute in subprocess with timeout
            result = subprocess.run(
                ["python", script_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmpdir,
                env={**os.environ, "PYTHONPATH": tmpdir},
            )

            elapsed = round(time.time() - start_time, 3)

            output = {
                "stdout": result.stdout[:5000],  # Truncate long output
                "stderr": result.stderr[:5000],
                "exit_code": result.returncode,
                "execution_time_seconds": elapsed,
                "success": result.returncode == 0,
            }

            logger.info(f"Code execution: exit={result.returncode}, time={elapsed}s")
            return json.dumps(output, ensure_ascii=False)

        except subprocess.TimeoutExpired:
            elapsed = round(time.time() - start_time, 3)
            return json.dumps({
                "error": f"Execution timed out after {timeout}s",
                "execution_time_seconds": elapsed,
                "success": False,
            })
        except Exception as e:
            return json.dumps({
                "error": f"Execution failed: {str(e)}",
                "success": False,
            })


# ============================================================
# Tool registry
# ============================================================

# All tools available to agents
ALL_TOOLS = [retrieve_knowledge, execute_code]

# Tools for specific agent types
LECTURER_TOOLS = [retrieve_knowledge]
CODER_TOOLS = [retrieve_knowledge, execute_code]
EVALUATOR_TOOLS = [retrieve_knowledge]


def get_tools_for_agent(agent_type: str) -> list:
    """Return the tool set for a given agent type."""
    tool_map = {
        "lecturer": LECTURER_TOOLS,
        "coder": CODER_TOOLS,
        "evaluator": EVALUATOR_TOOLS,
    }
    return tool_map.get(agent_type, ALL_TOOLS)
