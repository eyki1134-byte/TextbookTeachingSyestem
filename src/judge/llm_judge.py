"""
LLM-Judge automated evaluation system.

Evaluates agent outputs across multiple dimensions:
- Factual Accuracy (事实准确率)
- Code Correctness (代码正确率)
- Citation Quality (引用质量)
- Teaching Effectiveness (教学效果)

Produces a comprehensive evaluation report with scores and recommendations.
"""

import logging
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from openai import OpenAI

from src.config import (
    JUDGE_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
    JUDGE_SAMPLE_SIZE,
)
from src.judge.metrics import (
    EvalDimension,
    get_dimensions_for_agent,
    DEFAULT_DIMENSIONS,
)

logger = logging.getLogger(__name__)


@dataclass
class EvalScore:
    """Score for a single evaluation dimension."""

    dimension: str
    score: float
    max_score: float
    reasoning: str
    issues: List[str] = field(default_factory=list)
    highlights: List[str] = field(default_factory=list)


@dataclass
class EvalReport:
    """Complete evaluation report."""

    overall_score: float  # Weighted average
    max_overall_score: float
    dimension_scores: List[EvalScore]
    summary: str
    recommendations: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 2),
            "max_overall_score": self.max_overall_score,
            "normalized_score": round(self.overall_score / self.max_overall_score * 5, 2),
            "dimension_scores": [
                {
                    "dimension": ds.dimension,
                    "score": ds.score,
                    "max_score": ds.max_score,
                    "reasoning": ds.reasoning,
                    "issues": ds.issues,
                    "highlights": ds.highlights,
                }
                for ds in self.dimension_scores
            ],
            "summary": self.summary,
            "recommendations": self.recommendations,
            "metadata": self.metadata,
        }


class LLMJudge:
    """
    LLM-based automated evaluation judge.

    Evaluates agent responses against source documents across
    multiple quality dimensions using a separate LLM call.
    """

    def __init__(
        self,
        model: str = JUDGE_MODEL,
        api_key: str = LLM_API_KEY,
        base_url: Optional[str] = LLM_BASE_URL,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self._client = None  # Lazy init

    @property
    def client(self):
        """Lazy OpenAI client initialization."""
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url or None)
        return self._client

    def evaluate(
        self,
        query: str,
        response: str,
        agent_type: str = "lecturer",
        source_docs: Optional[List[str]] = None,
        ground_truth: Optional[str] = None,
    ) -> EvalReport:
        """
        Evaluate an agent's response.

        Args:
            query: The original user question.
            response: The agent's output to evaluate.
            agent_type: Which type of agent produced the response.
            source_docs: Retrieved source documents (for fact-checking).
            ground_truth: Optional ground truth answer for comparison.

        Returns:
            EvalReport with scores and recommendations.
        """
        dimensions = get_dimensions_for_agent(agent_type)
        scores = []

        for dim in dimensions:
            score = self._evaluate_dimension(
                dim, query, response, source_docs, ground_truth
            )
            scores.append(score)

        # Calculate weighted overall score
        total_weight = sum(d.weight for d in dimensions)
        weighted_sum = sum(
            s.score * d.weight for s, d in zip(scores, dimensions)
        )
        max_weighted = sum(d.max_score * d.weight for d in dimensions)

        overall = weighted_sum / total_weight if total_weight > 0 else 0
        max_overall = max_weighted / total_weight if total_weight > 0 else 5

        # Generate summary
        summary = self._generate_summary(query, response, scores, overall)

        # Generate recommendations
        recommendations = self._generate_recommendations(scores)

        return EvalReport(
            overall_score=overall,
            max_overall_score=max_overall,
            dimension_scores=scores,
            summary=summary,
            recommendations=recommendations,
            metadata={
                "agent_type": agent_type,
                "model": self.model,
                "num_source_docs": len(source_docs) if source_docs else 0,
            },
        )

    def _evaluate_dimension(
        self,
        dim: EvalDimension,
        query: str,
        response: str,
        source_docs: Optional[List[str]],
        ground_truth: Optional[str],
    ) -> EvalScore:
        """
        Evaluate a single dimension using the LLM.

        Returns an EvalScore with reasoning, issues, and highlights.
        """
        # Build the evaluation prompt
        sources_text = ""
        if source_docs:
            sources_text = "\n\n".join(
                f"[Source {i+1}]\n{doc[:1000]}"
                for i, doc in enumerate(source_docs[:5])
            )

        ground_truth_text = ""
        if ground_truth:
            ground_truth_text = f"\n\n## Ground Truth Answer\n{ground_truth[:1000]}"

        prompt = f"""You are an expert evaluator for an AI teaching system. Evaluate the AI's response on the following dimension.

## Evaluation Dimension
**{dim.name}** ({dim.key}): {dim.description}

## Scoring Rubric
{chr(10).join(dim.rubric)}

## User Query
{query[:1000]}

## Source Documents (for fact-checking)
{sources_text if sources_text else "No source documents provided."}
{ground_truth_text}

## AI Response to Evaluate
{response[:2000]}

## Instructions
Evaluate the response solely on the **{dim.name}** dimension. Output a JSON object:

```json
{{
  "score": <float between 0 and {dim.max_score}>,
  "reasoning": "<detailed explanation of the score>",
  "issues": ["<specific problem 1>", "<specific problem 2>"],
  "highlights": ["<what was done well 1>", "<what was done well 2>"]
}}
```

IMPORTANT: Output ONLY the JSON object. No other text."""

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )

            content = resp.choices[0].message.content
            parsed = self._parse_json_response(content)

            score = float(parsed.get("score", 3.0))
            score = max(0, min(score, dim.max_score))  # Clamp

            return EvalScore(
                dimension=dim.key,
                score=score,
                max_score=dim.max_score,
                reasoning=parsed.get("reasoning", "No reasoning provided"),
                issues=parsed.get("issues", []),
                highlights=parsed.get("highlights", []),
            )

        except Exception as e:
            logger.error(f"Dimension evaluation failed for {dim.key}: {e}")
            return EvalScore(
                dimension=dim.key,
                score=0,
                max_score=dim.max_score,
                reasoning=f"Evaluation error: {str(e)}",
            )

    def _generate_summary(
        self,
        query: str,
        response: str,
        scores: List[EvalScore],
        overall: float,
    ) -> str:
        """Generate an overall evaluation summary."""
        score_lines = "\n".join(
            f"- {s.dimension}: {s.score:.1f}/{s.max_score:.1f}"
            for s in scores
        )

        prompt = f"""Summarize the following AI teaching evaluation in 2-3 sentences.

Query: {query[:500]}
Response: {response[:500]}
Scores:
{score_lines}
Overall: {overall:.1f}/5.0

Write a brief, constructive summary in Chinese."""

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return f"Overall score: {overall:.1f}/5.0"

    def _generate_recommendations(self, scores: List[EvalScore]) -> List[str]:
        """Generate improvement recommendations based on scores."""
        recommendations = []

        for s in scores:
            if s.score < 3.0:
                recommendations.append(
                    f"[{s.dimension}] 需要显著改进：{s.reasoning[:100]}"
                )
            elif s.score < 4.0:
                recommendations.append(
                    f"[{s.dimension}] 有改进空间：{s.reasoning[:100]}"
                )

            # Add specific issues as recommendations
            for issue in s.issues:
                if issue not in recommendations:
                    recommendations.append(f"[{s.dimension}] {issue}")

        if not recommendations:
            recommendations.append("所有维度表现良好，继续保持！")

        return recommendations

    @staticmethod
    def _parse_json_response(content: str) -> dict:
        """Parse JSON from LLM response, handling markdown code blocks."""
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code block
        import re
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try finding any JSON object
        match = re.search(r'\{[^{}]*"score"[^{}]*\}', content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        logger.warning(f"Failed to parse judge response: {content[:200]}")
        return {"score": 3.0, "reasoning": "Failed to parse evaluation"}

    def batch_evaluate(
        self,
        samples: List[Dict[str, Any]],
        agent_type: str = "lecturer",
    ) -> List[EvalReport]:
        """
        Evaluate a batch of samples for statistical analysis.

        Args:
            samples: List of {"query": ..., "response": ..., "source_docs": ...}
            agent_type: Agent type for all samples.

        Returns:
            List of EvalReport for each sample.
        """
        reports = []
        for i, sample in enumerate(samples):
            logger.info(f"Evaluating sample {i+1}/{len(samples)}")
            report = self.evaluate(
                query=sample["query"],
                response=sample["response"],
                agent_type=agent_type,
                source_docs=sample.get("source_docs"),
                ground_truth=sample.get("ground_truth"),
            )
            reports.append(report)
        return reports

    def aggregate_scores(self, reports: List[EvalReport]) -> Dict[str, Any]:
        """
        Aggregate scores from multiple evaluation reports.

        Returns summary statistics across all dimensions.
        """
        if not reports:
            return {}

        dim_scores: Dict[str, List[float]] = {}
        overall_scores = []

        for report in reports:
            overall_scores.append(report.overall_score)
            for ds in report.dimension_scores:
                dim_scores.setdefault(ds.dimension, []).append(ds.score)

        import statistics

        aggregated = {
            "num_samples": len(reports),
            "overall_mean": statistics.mean(overall_scores),
            "overall_std": statistics.stdev(overall_scores) if len(overall_scores) > 1 else 0,
            "overall_min": min(overall_scores),
            "overall_max": max(overall_scores),
            "dimensions": {},
        }

        for dim, scores in dim_scores.items():
            aggregated["dimensions"][dim] = {
                "mean": round(statistics.mean(scores), 2),
                "std": round(statistics.stdev(scores), 2) if len(scores) > 1 else 0,
                "min": min(scores),
                "max": max(scores),
            }

        logger.info(
            f"Aggregated {len(reports)} evaluations: "
            f"mean={aggregated['overall_mean']:.2f}/5.0"
        )
        return aggregated
