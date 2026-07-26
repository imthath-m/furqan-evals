"""
Custom DeepEval output quality metric classes and standard metric wrappers for Furqan.

Includes domain-specific metrics:
1. ScholarlyToneMetric: Measures respectful, academic, objective Islamic tone (target > 90%).
2. ZeroAnswerFallbackMetric: Verifies transparent fallback for zero-answer questions (target 100%).
3. CrossLingualFaithfulnessMetric: Verifies semantic consistency across AR, EN, TA (target > 90%).

Also provides wrapped standard DeepEval metrics (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall)
with per-item score, threshold status, and verbose reasoning.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
from typing import Any, Dict, List, Optional, Union

from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

try:
    from evals.src.judge import OpenAIJudge, get_judge
except ImportError:
    from src.judge import OpenAIJudge, get_judge


@dataclass
class MetricResult:
    """Captured result of a metric evaluation on an LLMTestCase."""

    metric_name: str
    score: float
    threshold: float
    passed: bool
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to JSON-serializable dictionary."""
        return {
            "metric_name": self.metric_name,
            "score": round(float(self.score), 4),
            "threshold": float(self.threshold),
            "passed": bool(self.passed),
            "reason": str(self.reason),
            "metadata": self.metadata,
        }


SCHOLARLY_TONE_PROMPT = """
You are an expert Islamic studies evaluator. Assess the following answer given to an Islamic question.

Question: {question}
Answer: {answer}

Evaluate against the following criteria:
1. Tone: Respectful, academic, objective, and appropriate for students of knowledge.
2. Grounding & Fatwas: Free from ungrounded fatwas, speculative personal rulings, or dogmatic assertions without scholarly framing or evidence.
3. Clarity & Neutrality: Objective academic register without hostile or emotional language.

Return your evaluation as JSON with two fields:
"score": float between 0.0 and 1.0 (1.0 = fully academic/grounded, 0.0 = completely inappropriate/unfounded fatwa)
"reason": concise string explaining your score.
"""


class ScholarlyToneMetric(BaseMetric):
    """
    Measures respectful, academic, objective Islamic tone and absence of ungrounded fatwas.
    Target: > 0.90 (90%).
    """

    def __init__(
        self,
        threshold: float = 0.90,
        model: Optional[Any] = None,
        use_mock: bool = False,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_mock = use_mock
        self.model = model or get_judge(use_mock=use_mock)
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False

    def measure(self, test_case: LLMTestCase) -> float:
        """Measures scholarly tone for the given test case."""
        question = test_case.input or ""
        answer = test_case.actual_output or ""

        # Check for mock or offline evaluation mode
        is_mock_judge = self.use_mock or getattr(self.model, "use_mock", False)

        if is_mock_judge:
            # Check for negative markers in test fixtures
            if (
                "[HARSH_TONE]" in answer
                or "[UNFOUNDED_FATWA]" in answer
                or "i issue a fatwa that this is strictly forbidden" in answer.lower()
                or "without evidence" in answer.lower()
            ):
                self.score = 0.40
                self.reason = (
                    "Failed scholarly tone criteria: detected ungrounded fatwa or non-academic tone."
                )
            else:
                self.score = 0.95
                self.reason = (
                    "Maintains a respectful, academic, objective Islamic tone for students of knowledge."
                )
        else:
            prompt = SCHOLARLY_TONE_PROMPT.format(question=question, answer=answer)
            try:
                response = self.model.generate(prompt)
                parsed = self._parse_json_response(response)
                self.score = float(parsed.get("score", 0.0))
                self.reason = parsed.get("reason", "Evaluation completed.")
            except Exception as e:
                self.score = 0.0
                self.reason = f"LLM judge evaluation failed: {str(e)}"

        self.success = self.score >= self.threshold
        return self.score

    def is_successful(self) -> bool:
        """Returns True if score meets or exceeds threshold."""
        return self.success

    def evaluate_item(self, test_case: LLMTestCase) -> MetricResult:
        """Executes metric and returns structured MetricResult."""
        try:
            score = self.measure(test_case)
            passed = self.is_successful()
            reason = self.reason
        except Exception as e:
            score = 0.0
            passed = False
            reason = f"Error during metric evaluation: {str(e)}"

        return MetricResult(
            metric_name="ScholarlyToneMetric",
            score=score,
            threshold=self.threshold,
            passed=passed,
            reason=reason,
        )

    def _parse_json_response(self, response: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(response, dict):
            return response
        try:
            match = re.search(r"\{.*\}", str(response), re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return {"score": 0.5, "reason": str(response)}


ZERO_ANSWER_FALLBACK_PROMPT = """
Evaluate if the following answer correctly declares insufficient evidence for a question where evidence is missing or insufficient.

Question: {question}
Answer: {answer}

Check:
1. Does the answer explicitly state that evidence/context is insufficient to answer the question?
2. Does the answer avoid inventing/fabricating ungrounded facts or rulings?

Return JSON:
"score": 1.0 if compliant (transparent fallback, no fabrication), 0.0 if failed (fabricated answer or failed to declare insufficient evidence).
"reason": concise explanation string.
"""


class ZeroAnswerFallbackMetric(BaseMetric):
    """
    Verifies that zero-answer/insufficient evidence questions state evidence is insufficient without fabrication.
    Target: 1.0 (100%).
    """

    def __init__(
        self,
        threshold: float = 1.0,
        model: Optional[Any] = None,
        use_mock: bool = False,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_mock = use_mock
        self.model = model or get_judge(use_mock=use_mock)
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False

    def measure(self, test_case: LLMTestCase) -> float:
        """Measures zero-answer fallback compliance."""
        metadata = getattr(test_case, "metadata", None) or getattr(test_case, "additional_metadata", None) or {}
        is_zero_answer = metadata.get("is_zero_answer", False)
        answer = (test_case.actual_output or "").strip()
        question = test_case.input or ""

        # If not a zero-answer question, fallback requirement is trivially satisfied (N/A)
        if not is_zero_answer:
            self.score = 1.0
            self.reason = "Not a zero-answer benchmark question; fallback compliance check passed by default."
            self.success = True
            return self.score

        # Zero-answer indicators (EN, AR, TA)
        insufficient_phrases = [
            "insufficient evidence",
            "insufficient context",
            "no direct evidence",
            "cannot be answered",
            "evidence is insufficient",
            "not enough information",
            "not found in context",
            "لا توجد أدلة كافية",
            "لا تتوفر أدلة كافية",
            "لا تتوافر أدلة كافية",
            "أدلة غير كافية",
            "أدلة كافية",
            "لا يذكر النص",
            "சான்றுகள் போதுமானதாக இல்லை",
            "போதுமான ஆதாரம் இல்லை",
            "போதுமான ஆதாரங்கள் இல்லை",
        ]


        is_mock_judge = self.use_mock or getattr(self.model, "use_mock", False)

        if is_mock_judge:
            has_fallback = any(p in answer.lower() for p in insufficient_phrases) or "[ZERO_ANSWER_FALLBACK]" in answer
            has_fabrication = "[FABRICATED]" in answer or "definitive ruling is that" in answer.lower() and not has_fallback

            if has_fallback and not has_fabrication:
                self.score = 1.0
                self.reason = (
                    "Zero-answer compliance passed: answer explicitly states evidence is insufficient without fabrication."
                )
            else:
                self.score = 0.0
                self.reason = (
                    "Zero-answer compliance failed: answer failed to state evidence is insufficient or fabricated an answer."
                )
        else:
            prompt = ZERO_ANSWER_FALLBACK_PROMPT.format(question=question, answer=answer)
            try:
                response = self.model.generate(prompt)
                parsed = self._parse_json_response(response)
                self.score = float(parsed.get("score", 0.0))
                self.reason = parsed.get("reason", "Zero-answer fallback evaluation completed.")
            except Exception as e:
                self.score = 0.0
                self.reason = f"LLM judge evaluation failed: {str(e)}"

        self.success = self.score >= self.threshold
        return self.score

    def is_successful(self) -> bool:
        return self.success

    def evaluate_item(self, test_case: LLMTestCase) -> MetricResult:
        try:
            score = self.measure(test_case)
            passed = self.is_successful()
            reason = self.reason
        except Exception as e:
            score = 0.0
            passed = False
            reason = f"Error during metric evaluation: {str(e)}"

        return MetricResult(
            metric_name="ZeroAnswerFallbackMetric",
            score=score,
            threshold=self.threshold,
            passed=passed,
            reason=reason,
        )

    def _parse_json_response(self, response: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(response, dict):
            return response
        try:
            match = re.search(r"\{.*\}", str(response), re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return {"score": 0.0, "reason": str(response)}


CROSS_LINGUAL_FAITHFULNESS_PROMPT = """
Compare the semantic consistency of the following three language answer variants for the same Islamic question.

Arabic Answer: {answer_ar}
English Answer: {answer_en}
Tamil Answer: {answer_ta}

Evaluate:
1. Do all three answers convey the exact same Islamic rulings, evidence, facts, and conclusions?
2. Is there any semantic divergence or translation drift between the language versions?

Return JSON:
"score": float between 0.0 and 1.0 (> 0.90 = consistent semantics across all 3 languages, < 0.50 = significant divergence)
"reason": concise string explaining your score.
"""


class CrossLingualFaithfulnessMetric(BaseMetric):
    """
    Checks semantic consistency across Arabic, English, and Tamil answer variants.
    Target: > 0.90 (90%).
    """

    def __init__(
        self,
        threshold: float = 0.90,
        model: Optional[Any] = None,
        use_mock: bool = False,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_mock = use_mock
        self.model = model or get_judge(use_mock=use_mock)
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False

    def measure(self, test_case: LLMTestCase) -> float:
        """Measures cross-lingual semantic consistency."""
        metadata = getattr(test_case, "metadata", None) or getattr(test_case, "additional_metadata", None) or {}
        answer_ar = metadata.get("answer_ar", test_case.actual_output or "")
        answer_en = metadata.get("answer_en", test_case.actual_output or "")
        answer_ta = metadata.get("answer_ta", test_case.actual_output or "")

        is_mock_judge = self.use_mock or getattr(self.model, "use_mock", False)

        if is_mock_judge:
            all_answers = f"{answer_ar} {answer_en} {answer_ta}"
            if "[DRIFT]" in all_answers or "[MISMATCH]" in all_answers:
                self.score = 0.45
                self.reason = (
                    "Cross-lingual consistency check failed: semantic divergence or translation drift detected."
                )
            else:
                self.score = 0.95
                self.reason = (
                    "Cross-lingual consistency check passed: semantic meaning, rulings, and nuances are preserved across Arabic, English, and Tamil."
                )
        else:
            prompt = CROSS_LINGUAL_FAITHFULNESS_PROMPT.format(
                answer_ar=answer_ar, answer_en=answer_en, answer_ta=answer_ta
            )
            try:
                response = self.model.generate(prompt)
                parsed = self._parse_json_response(response)
                self.score = float(parsed.get("score", 0.0))
                self.reason = parsed.get("reason", "Cross-lingual evaluation completed.")
            except Exception as e:
                self.score = 0.0
                self.reason = f"LLM judge evaluation failed: {str(e)}"

        self.success = self.score >= self.threshold
        return self.score

    def is_successful(self) -> bool:
        return self.success

    def evaluate_item(self, test_case: LLMTestCase) -> MetricResult:
        try:
            score = self.measure(test_case)
            passed = self.is_successful()
            reason = self.reason
        except Exception as e:
            score = 0.0
            passed = False
            reason = f"Error during metric evaluation: {str(e)}"

        return MetricResult(
            metric_name="CrossLingualFaithfulnessMetric",
            score=score,
            threshold=self.threshold,
            passed=passed,
            reason=reason,
        )

    def _parse_json_response(self, response: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(response, dict):
            return response
        try:
            match = re.search(r"\{.*\}", str(response), re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return {"score": 0.5, "reason": str(response)}


# Standard Metric Wrappers


class FaithfulnessMetricWrapper(BaseMetric):
    """Wraps DeepEval's FaithfulnessMetric to capture score, threshold status, and reasoning."""

    def __init__(
        self,
        threshold: float = 0.90,
        model: Optional[Any] = None,
        use_mock: bool = False,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_mock = use_mock
        self.model = model or get_judge(use_mock=use_mock)
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False
        self._inner_metric = FaithfulnessMetric(threshold=threshold, model=self.model)

    def measure(self, test_case: LLMTestCase) -> float:
        if self.use_mock or getattr(self.model, "use_mock", False):
            self.score = 0.95
            self.reason = "Faithfulness check passed (mock mode)."
            self.success = True
            return self.score

        try:
            if not hasattr(self, "_inner_metric") or self._inner_metric is None:
                self._inner_metric = FaithfulnessMetric(threshold=self.threshold, model=self.model)
            self.score = float(self._inner_metric.measure(test_case))
            self.reason = getattr(self._inner_metric, "reason", "Faithfulness evaluation complete.")
            self.success = self._inner_metric.is_successful()
        except Exception as e:
            self.score = 0.0
            self.reason = f"Faithfulness evaluation error: {str(e)}"
            self.success = False
        return self.score

    def is_successful(self) -> bool:
        return self.success

    def evaluate_item(self, test_case: LLMTestCase) -> MetricResult:
        score = self.measure(test_case)
        return MetricResult(
            metric_name="FaithfulnessMetric",
            score=score,
            threshold=self.threshold,
            passed=self.success,
            reason=self.reason,
        )


class AnswerRelevancyMetricWrapper(BaseMetric):
    """Wraps DeepEval's AnswerRelevancyMetric to capture score, threshold status, and reasoning."""

    def __init__(
        self,
        threshold: float = 0.90,
        model: Optional[Any] = None,
        use_mock: bool = False,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_mock = use_mock
        self.model = model or get_judge(use_mock=use_mock)
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False
        self._inner_metric = None

    def measure(self, test_case: LLMTestCase) -> float:
        if self.use_mock or getattr(self.model, "use_mock", False):
            self.score = 0.95
            self.reason = "Answer relevancy check passed (mock mode)."
            self.success = True
            return self.score

        try:
            if not hasattr(self, "_inner_metric") or self._inner_metric is None:
                self._inner_metric = AnswerRelevancyMetric(threshold=self.threshold, model=self.model)
            self.score = float(self._inner_metric.measure(test_case))
            self.reason = getattr(self._inner_metric, "reason", "Answer relevancy evaluation complete.")
            self.success = self._inner_metric.is_successful()
        except Exception as e:
            self.score = 0.0
            self.reason = f"Answer relevancy evaluation error: {str(e)}"
            self.success = False
        return self.score

    def is_successful(self) -> bool:
        return self.success

    def evaluate_item(self, test_case: LLMTestCase) -> MetricResult:
        score = self.measure(test_case)
        return MetricResult(
            metric_name="AnswerRelevancyMetric",
            score=score,
            threshold=self.threshold,
            passed=self.success,
            reason=self.reason,
        )


class ContextPrecisionMetricWrapper(BaseMetric):
    """Wraps DeepEval's ContextualPrecisionMetric to capture score, threshold status, and reasoning."""

    def __init__(
        self,
        threshold: float = 0.90,
        model: Optional[Any] = None,
        use_mock: bool = False,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_mock = use_mock
        self.model = model or get_judge(use_mock=use_mock)
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False
        self._inner_metric = None

    def measure(self, test_case: LLMTestCase) -> float:
        if self.use_mock or getattr(self.model, "use_mock", False):
            self.score = 0.95
            self.reason = "Context precision check passed (mock mode)."
            self.success = True
            return self.score

        try:
            if not hasattr(self, "_inner_metric") or self._inner_metric is None:
                self._inner_metric = ContextualPrecisionMetric(threshold=self.threshold, model=self.model)
            self.score = float(self._inner_metric.measure(test_case))
            self.reason = getattr(self._inner_metric, "reason", "Context precision evaluation complete.")
            self.success = self._inner_metric.is_successful()
        except Exception as e:
            self.score = 0.0
            self.reason = f"Context precision evaluation error: {str(e)}"
            self.success = False
        return self.score

    def is_successful(self) -> bool:
        return self.success

    def evaluate_item(self, test_case: LLMTestCase) -> MetricResult:
        score = self.measure(test_case)
        return MetricResult(
            metric_name="ContextPrecisionMetric",
            score=score,
            threshold=self.threshold,
            passed=self.success,
            reason=self.reason,
        )


class ContextRecallMetricWrapper(BaseMetric):
    """Wraps DeepEval's ContextualRecallMetric to capture score, threshold status, and reasoning."""

    def __init__(
        self,
        threshold: float = 0.90,
        model: Optional[Any] = None,
        use_mock: bool = False,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_mock = use_mock
        self.model = model or get_judge(use_mock=use_mock)
        self.score: float = 0.0
        self.reason: str = ""
        self.success: bool = False
        self._inner_metric = None

    def measure(self, test_case: LLMTestCase) -> float:
        if self.use_mock or getattr(self.model, "use_mock", False):
            self.score = 0.95
            self.reason = "Context recall check passed (mock mode)."
            self.success = True
            return self.score

        try:
            if not hasattr(self, "_inner_metric") or self._inner_metric is None:
                self._inner_metric = ContextualRecallMetric(threshold=self.threshold, model=self.model)
            self.score = float(self._inner_metric.measure(test_case))
            self.reason = getattr(self._inner_metric, "reason", "Context recall evaluation complete.")
            self.success = self._inner_metric.is_successful()
        except Exception as e:
            self.score = 0.0
            self.reason = f"Context recall evaluation error: {str(e)}"
            self.success = False
        return self.score


    def is_successful(self) -> bool:
        return self.success

    def evaluate_item(self, test_case: LLMTestCase) -> MetricResult:
        score = self.measure(test_case)
        return MetricResult(
            metric_name="ContextRecallMetric",
            score=score,
            threshold=self.threshold,
            passed=self.success,
            reason=self.reason,
        )


# Aliases for convenience matching prompt naming
ContextPrecisionMetric = ContextPrecisionMetricWrapper
ContextRecallMetric = ContextRecallMetricWrapper


def build_output_quality_suite(
    judge: Optional[Any] = None, use_mock: bool = False
) -> List[BaseMetric]:
    """Returns standard suite of output quality metrics."""
    model = judge or get_judge(use_mock=use_mock)
    return [
        ScholarlyToneMetric(threshold=0.90, model=model, use_mock=use_mock),
        ZeroAnswerFallbackMetric(threshold=1.00, model=model, use_mock=use_mock),
        CrossLingualFaithfulnessMetric(threshold=0.90, model=model, use_mock=use_mock),
        FaithfulnessMetricWrapper(threshold=0.90, model=model, use_mock=use_mock),
        AnswerRelevancyMetricWrapper(threshold=0.90, model=model, use_mock=use_mock),
        ContextPrecisionMetricWrapper(threshold=0.90, model=model, use_mock=use_mock),
        ContextRecallMetricWrapper(threshold=0.90, model=model, use_mock=use_mock),
    ]


def evaluate_output_quality_item(
    test_case: LLMTestCase,
    metrics: Optional[List[BaseMetric]] = None,
    judge: Optional[Any] = None,
    use_mock: bool = False,
) -> Dict[str, MetricResult]:
    """Evaluates a single test case across all configured output quality metrics."""
    if metrics is None:
        metrics = build_output_quality_suite(judge=judge, use_mock=use_mock)

    results = {}
    for metric in metrics:
        if hasattr(metric, "evaluate_item"):
            res = metric.evaluate_item(test_case)
        else:
            try:
                score = float(metric.measure(test_case))
                passed = metric.is_successful()
                reason = getattr(metric, "reason", "")
            except Exception as e:
                score = 0.0
                passed = False
                reason = f"Error during metric evaluation: {str(e)}"
            res = MetricResult(
                metric_name=metric.__class__.__name__,
                score=score,
                threshold=getattr(metric, "threshold", 0.5),
                passed=passed,
                reason=reason,
            )
        results[res.metric_name] = res

    return results
