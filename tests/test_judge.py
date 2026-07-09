"""
Unit tests for the LLM-Judge evaluation system.

Tests evaluation dimensions, scoring, and report generation.
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.judge.metrics import (
    EvalDimension,
    FACTUAL_ACCURACY,
    CODE_CORRECTNESS,
    CITATION_QUALITY,
    TEACHING_EFFECTIVENESS,
    get_dimensions_for_agent,
    DEFAULT_DIMENSIONS,
)
from src.judge.llm_judge import LLMJudge, EvalScore, EvalReport


class TestEvalDimensions:
    """Tests for evaluation dimensions."""

    def test_dimension_creation(self):
        """Test creating an evaluation dimension."""
        dim = EvalDimension(
            name="Test Dim",
            key="test_dim",
            description="A test dimension",
            max_score=10.0,
            weight=1.5,
            rubric=["10: Excellent", "5: Average", "0: Poor"],
        )
        assert dim.name == "Test Dim"
        assert dim.key == "test_dim"
        assert dim.max_score == 10.0
        assert dim.weight == 1.5

    def test_default_dimensions(self):
        """Test that default dimensions are set up correctly."""
        assert len(DEFAULT_DIMENSIONS) == 4
        keys = [d.key for d in DEFAULT_DIMENSIONS]
        assert "factual_accuracy" in keys
        assert "code_correctness" in keys
        assert "citation_quality" in keys
        assert "teaching_effectiveness" in keys

    def test_factual_accuracy_rubric(self):
        """Test factual accuracy has a proper rubric."""
        assert len(FACTUAL_ACCURACY.rubric) == 5
        assert FACTUAL_ACCURACY.max_score == 5.0

    def test_code_correctness_rubric(self):
        """Test code correctness has a proper rubric."""
        assert len(CODE_CORRECTNESS.rubric) == 5
        assert CODE_CORRECTNESS.max_score == 5.0

    def test_dimensions_for_lecturer(self):
        """Test lecturer-appropriate dimensions."""
        dims = get_dimensions_for_agent("lecturer")
        keys = [d.key for d in dims]
        assert "factual_accuracy" in keys
        assert "citation_quality" in keys
        assert "teaching_effectiveness" in keys
        assert "code_correctness" not in keys  # Lecturer doesn't need code eval

    def test_dimensions_for_coder(self):
        """Test coder-appropriate dimensions."""
        dims = get_dimensions_for_agent("coder")
        keys = [d.key for d in dims]
        assert "code_correctness" in keys
        assert "factual_accuracy" in keys
        assert "teaching_effectiveness" in keys

    def test_dimensions_for_evaluator(self):
        """Test evaluator-appropriate dimensions."""
        dims = get_dimensions_for_agent("evaluator")
        keys = [d.key for d in dims]
        assert "factual_accuracy" in keys
        assert "teaching_effectiveness" in keys


class TestEvalScore:
    """Tests for EvalScore dataclass."""

    def test_score_creation(self):
        """Test creating an evaluation score."""
        score = EvalScore(
            dimension="factual_accuracy",
            score=4.5,
            max_score=5.0,
            reasoning="The response is factually accurate.",
            issues=[],
            highlights=["Well-cited sources"],
        )
        assert score.score == 4.5
        assert score.max_score == 5.0
        assert score.dimension == "factual_accuracy"


class TestEvalReport:
    """Tests for EvalReport dataclass."""

    def test_report_to_dict(self):
        """Test converting a report to dictionary."""
        scores = [
            EvalScore(
                dimension="factual_accuracy",
                score=4.0,
                max_score=5.0,
                reasoning="Good accuracy.",
            ),
            EvalScore(
                dimension="teaching_effectiveness",
                score=4.5,
                max_score=5.0,
                reasoning="Clear teaching.",
            ),
        ]

        report = EvalReport(
            overall_score=4.25,
            max_overall_score=5.0,
            dimension_scores=scores,
            summary="Good performance.",
            recommendations=["Keep up the good work!"],
        )

        report_dict = report.to_dict()
        assert report_dict["overall_score"] == 4.25
        assert report_dict["normalized_score"] <= 5.0
        assert len(report_dict["dimension_scores"]) == 2
        assert report_dict["summary"] == "Good performance."


class TestLLMJudge:
    """Tests for the LLM-Judge."""

    @patch("src.judge.llm_judge.OpenAI")
    def test_parse_json_response(self, mock_openai):
        """Test JSON parsing from judge response."""
        judge = LLMJudge()

        # Direct JSON
        result = judge._parse_json_response('{"score": 4.5, "reasoning": "test"}')
        assert result["score"] == 4.5

        # JSON in markdown code block
        result = judge._parse_json_response(
            '```json\n{"score": 3.5, "reasoning": "ok", "issues": ["some issue"]}\n```'
        )
        assert result["score"] == 3.5
        assert "some issue" in result["issues"]

        # JSON embedded in text
        result = judge._parse_json_response(
            'Here is my evaluation: {"score": 4.0, "reasoning": "good"} Hope this helps.'
        )
        assert result["score"] == 4.0

        # Invalid content
        result = judge._parse_json_response("No JSON here at all!")
        assert result["score"] == 3.0  # Default fallback

    @patch("src.judge.llm_judge.OpenAI")
    def test_evaluate_dimension(self, mock_openai):
        """Test single dimension evaluation."""
        # Mock the OpenAI client
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"score": 4.2, "reasoning": "Good accuracy.", "issues": [], "highlights": ["Well cited"]}'
                )
            )
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        judge = LLMJudge()
        score = judge._evaluate_dimension(
            FACTUAL_ACCURACY,
            query="What is Python?",
            response="Python is a programming language.",
            source_docs=["Python is a high-level programming language."],
            ground_truth=None,
        )

        assert score.dimension == "factual_accuracy"
        assert score.score == 4.2
        assert score.max_score == 5.0
        assert "Well cited" in score.highlights

    @patch("src.judge.llm_judge.OpenAI")
    def test_evaluate_full_report(self, mock_openai):
        """Test full evaluation report generation."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"score": 4.0, "reasoning": "Good.", "issues": [], "highlights": []}'
                )
            )
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        judge = LLMJudge()
        report = judge.evaluate(
            query="What is Python?",
            response="Python is a programming language.",
            agent_type="lecturer",
            source_docs=["Python is a high-level programming language."],
        )

        assert report.overall_score > 0
        assert report.max_overall_score > 0
        assert len(report.dimension_scores) > 0
        assert report.to_dict() is not None

    @patch("src.judge.llm_judge.OpenAI")
    def test_aggregate_scores(self, mock_openai):
        """Test score aggregation across reports."""
        # LLMJudge with lazy client — won't trigger API call
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        judge = LLMJudge()

        report1 = EvalReport(
            overall_score=4.0,
            max_overall_score=5.0,
            dimension_scores=[
                EvalScore(dimension="factual_accuracy", score=4.0, max_score=5.0, reasoning=""),
                EvalScore(dimension="teaching_effectiveness", score=4.5, max_score=5.0, reasoning=""),
            ],
            summary="Good",
            recommendations=[],
        )

        report2 = EvalReport(
            overall_score=3.0,
            max_overall_score=5.0,
            dimension_scores=[
                EvalScore(dimension="factual_accuracy", score=3.0, max_score=5.0, reasoning=""),
                EvalScore(dimension="teaching_effectiveness", score=3.5, max_score=5.0, reasoning=""),
            ],
            summary="Average",
            recommendations=[],
        )

        aggregated = judge.aggregate_scores([report1, report2])
        assert aggregated["num_samples"] == 2
        assert 3.0 <= aggregated["overall_mean"] <= 4.0
        assert "dimensions" in aggregated


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
