"""
Evaluation metrics definitions for the LLM-Judge system.

Defines the dimensions, rubrics, and scoring schemas for automated evaluation.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class EvalDimension:
    """A single evaluation dimension."""

    name: str
    key: str
    description: str
    max_score: float = 5.0
    weight: float = 1.0
    rubric: List[str] = field(default_factory=list)


# ============================================================
# Standard Evaluation Dimensions
# ============================================================

FACTUAL_ACCURACY = EvalDimension(
    name="事实准确率",
    key="factual_accuracy",
    description="评估回答中的事实性内容是否与源文档一致，是否存在编造或错误信息。",
    max_score=5.0,
    weight=1.2,
    rubric=[
        "5: 所有事实准确无误，与源文档完全一致",
        "4: 主要事实正确，仅有极少数次要细节偏差",
        "3: 大部分事实正确，但有少量错误或遗漏",
        "2: 存在多处事实错误或编造内容",
        "1: 大量错误信息，与源文档严重不符",
    ],
)

CODE_CORRECTNESS = EvalDimension(
    name="代码正确率",
    key="code_correctness",
    description="评估生成的代码是否可执行、逻辑正确、无bug。",
    max_score=5.0,
    weight=1.0,
    rubric=[
        "5: 代码完全正确，可直接运行，输出符合预期",
        "4: 代码基本正确，仅有极小的语法或逻辑问题",
        "3: 代码思路正确但存在一些错误需要修改",
        "2: 代码有明显逻辑错误，无法正常运行",
        "1: 代码完全错误或与需求无关",
    ],
)

CITATION_QUALITY = EvalDimension(
    name="引用质量",
    key="citation_quality",
    description="评估回答中引用的相关性、完整性和准确性。",
    max_score=5.0,
    weight=0.8,
    rubric=[
        "5: 引用精准、相关且完整，清晰标注来源",
        "4: 引用相关且基本完整，来源标注较清晰",
        "3: 引用大体相关但不够完整，来源标注模糊",
        "2: 引用与问题关联度低，或缺少来源标注",
        "1: 无引用或引用完全无关",
    ],
)

TEACHING_EFFECTIVENESS = EvalDimension(
    name="教学效果",
    key="teaching_effectiveness",
    description="评估讲解的清晰度、逻辑性、适应性和教育价值。",
    max_score=5.0,
    weight=1.0,
    rubric=[
        "5: 讲解清晰透彻，逻辑严密，举例恰当，启发性强",
        "4: 讲解清晰有逻辑，举例合理，有助于理解",
        "3: 讲解基本清晰但缺乏深度或例子不够恰当",
        "2: 讲解混乱或不完整，缺乏逻辑性",
        "1: 完全不具备教学价值",
    ],
)

# ============================================================
# Dimension Registry
# ============================================================

DEFAULT_DIMENSIONS = [
    FACTUAL_ACCURACY,
    CODE_CORRECTNESS,
    CITATION_QUALITY,
    TEACHING_EFFECTIVENESS,
]


def get_dimensions_for_agent(agent_type: str) -> List[EvalDimension]:
    """
    Get relevant evaluation dimensions for a specific agent type.

    Different agents emphasize different dimensions:
    - Lecturer: factual_accuracy, citation_quality, teaching_effectiveness
    - Coder: code_correctness, factual_accuracy, teaching_effectiveness
    - Evaluator: factual_accuracy, teaching_effectiveness
    """
    dimension_keys = {
        "lecturer": ["factual_accuracy", "citation_quality", "teaching_effectiveness"],
        "coder": ["code_correctness", "factual_accuracy", "teaching_effectiveness"],
        "evaluator": ["factual_accuracy", "teaching_effectiveness"],
    }

    keys = dimension_keys.get(agent_type, ["factual_accuracy", "teaching_effectiveness"])
    return [d for d in DEFAULT_DIMENSIONS if d.key in keys]
