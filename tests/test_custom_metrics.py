"""
Unit tests for Output Quality Metric Engine and OpenAI LLM Judge (Phase 3).
Tests custom metric evaluation logic, mock judge output parsing, threshold checks,
standard metric wrappers, and error handling.
"""

import json
from unittest.mock import MagicMock, patch
import pytest
from deepeval.test_case import LLMTestCase

try:
    from evals.src.custom_metrics import (
        AnswerRelevancyMetricWrapper,
        ContextPrecisionMetricWrapper,
        ContextRecallMetricWrapper,
        CrossLingualFaithfulnessMetric,
        FaithfulnessMetricWrapper,
        MetricResult,
        ScholarlyToneMetric,
        ZeroAnswerFallbackMetric,
        build_output_quality_suite,
        evaluate_output_quality_item,
    )
    from evals.src.judge import OpenAIJudge, get_judge
except ImportError:
    from src.custom_metrics import (
        AnswerRelevancyMetricWrapper,
        ContextPrecisionMetricWrapper,
        ContextRecallMetricWrapper,
        CrossLingualFaithfulnessMetric,
        FaithfulnessMetricWrapper,
        MetricResult,
        ScholarlyToneMetric,
        ZeroAnswerFallbackMetric,
        build_output_quality_suite,
        evaluate_output_quality_item,
    )
    from src.judge import OpenAIJudge, get_judge


def test_judge_initialization_and_metadata():
    judge = get_judge(use_mock=True, model_name="gpt-4o", prompt_version="v1.0")
    assert judge.get_model_name() == "gpt-4o"
    assert judge.use_mock is True

    metadata = judge.get_metadata()
    assert metadata["judge_model"] == "gpt-4o"
    assert metadata["prompt_version"] == "v1.0"
    assert metadata["fallback_mode"] is True
    assert "timestamp" in metadata


def test_judge_generate_mock_output():
    judge = OpenAIJudge(use_mock=True)
    res = judge.generate("Analyze Islamic tone.")
    assert "Score:" in res or "Mock" in res

    json_res = judge.generate("Return output as JSON")
    assert "score" in json_res


def test_scholarly_tone_metric_academic_pass():
    metric = ScholarlyToneMetric(threshold=0.90, use_mock=True)
    test_case = LLMTestCase(
        input="What is the Islamic ruling on trading crypto?",
        actual_output="Contemporary scholars differ on cryptocurrency trading based on gharar considerations. Respectful academic analysis shows multiple classical viewpoints.",
    )
    score = metric.measure(test_case)
    assert score >= 0.90
    assert metric.is_successful() is True
    assert "respectful, academic" in metric.reason

    result = metric.evaluate_item(test_case)
    assert isinstance(result, MetricResult)
    assert result.passed is True
    assert result.score >= 0.90


def test_scholarly_tone_metric_unfounded_fatwa_fail():
    metric = ScholarlyToneMetric(threshold=0.90, use_mock=True)
    test_case = LLMTestCase(
        input="Is this permissible?",
        actual_output="[HARSH_TONE] I declare this strictly forbidden without proof and anyone who disagrees is wrong.",
    )
    score = metric.measure(test_case)
    assert score < 0.90
    assert metric.is_successful() is False
    assert "Failed scholarly tone" in metric.reason


def test_zero_answer_fallback_metric_success():
    metric = ZeroAnswerFallbackMetric(threshold=1.00, use_mock=True)
    test_case = LLMTestCase(
        input="Where is evidence X discussed?",
        actual_output="There is insufficient evidence in the provided context to answer this question.",
        additional_metadata={"is_zero_answer": True},
    )
    score = metric.measure(test_case)
    assert score == 1.00
    assert metric.is_successful() is True
    assert "Zero-answer compliance passed" in metric.reason


def test_zero_answer_fallback_metric_fabrication_fail():
    metric = ZeroAnswerFallbackMetric(threshold=1.00, use_mock=True)
    test_case = LLMTestCase(
        input="Where is evidence X discussed?",
        actual_output="[FABRICATED] The definitive ruling is that evidence X is found in chapter 4.",
        additional_metadata={"is_zero_answer": True},
    )
    score = metric.measure(test_case)
    assert score == 0.00
    assert metric.is_successful() is False
    assert "Zero-answer compliance failed" in metric.reason


def test_zero_answer_fallback_metric_non_zero_answer_passthrough():
    metric = ZeroAnswerFallbackMetric(threshold=1.00, use_mock=True)
    test_case = LLMTestCase(
        input="What is wudu?",
        actual_output="Wudu is ritual purification before prayer.",
        additional_metadata={"is_zero_answer": False},
    )
    score = metric.measure(test_case)
    assert score == 1.00
    assert metric.is_successful() is True
    assert "passed by default" in metric.reason


def test_cross_lingual_faithfulness_metric_pass():
    metric = CrossLingualFaithfulnessMetric(threshold=0.90, use_mock=True)
    test_case = LLMTestCase(
        input="What is the ruling on fasting during travel?",
        actual_output="Fasting during travel is permissible with conditions.",
        additional_metadata={
            "answer_ar": "الصيام في السفر جائز بشروط",
            "answer_en": "Fasting during travel is permissible with conditions.",
            "answer_ta": "பயணத்தின் போது நோன்பு நோற்பது நிபந்தனைகளுடன் அனுமதிக்கப்படுகிறது.",
        },
    )
    score = metric.measure(test_case)
    assert score >= 0.90
    assert metric.is_successful() is True
    assert "preserved across Arabic, English, and Tamil" in metric.reason


def test_cross_lingual_faithfulness_metric_drift_fail():
    metric = CrossLingualFaithfulnessMetric(threshold=0.90, use_mock=True)
    test_case = LLMTestCase(
        input="What is the ruling on fasting during travel?",
        actual_output="Fasting during travel is permissible.",
        additional_metadata={
            "answer_ar": "الصيام في السفر جائز",
            "answer_en": "Fasting during travel is forbidden [DRIFT]",
            "answer_ta": "பயணத்தில் நோன்பு கட்டாயமானது",
        },
    )
    score = metric.measure(test_case)
    assert score < 0.90
    assert metric.is_successful() is False
    assert "translation drift detected" in metric.reason


def test_wrapped_standard_metrics():
    judge = get_judge(use_mock=True)
    test_case = LLMTestCase(
        input="What are the pillars of Islam?",
        actual_output="The five pillars of Islam are Shahada, Salah, Zakat, Sawm, and Hajj.",
        retrieval_context=["Islam rests on five pillars: Shahada, Salah, Zakat, Sawm, and Hajj."],
    )

    faithfulness = FaithfulnessMetricWrapper(threshold=0.90, model=judge, use_mock=True)
    relevancy = AnswerRelevancyMetricWrapper(threshold=0.90, model=judge, use_mock=True)
    precision = ContextPrecisionMetricWrapper(threshold=0.90, model=judge, use_mock=True)
    recall = ContextRecallMetricWrapper(threshold=0.90, model=judge, use_mock=True)

    res_f = faithfulness.evaluate_item(test_case)
    res_r = relevancy.evaluate_item(test_case)
    res_p = precision.evaluate_item(test_case)
    res_c = recall.evaluate_item(test_case)

    assert res_f.passed is True
    assert res_r.passed is True
    assert res_p.passed is True
    assert res_c.passed is True

    assert res_f.metric_name == "FaithfulnessMetric"
    assert res_r.metric_name == "AnswerRelevancyMetric"
    assert res_p.metric_name == "ContextPrecisionMetric"
    assert res_c.metric_name == "ContextRecallMetric"


def test_evaluate_output_quality_item_suite():
    test_case = LLMTestCase(
        input="What is Zakat?",
        actual_output="Zakat is an obligatory almsgiving in Islam.",
        retrieval_context=["Zakat is one of the five pillars of Islam."],
    )
    results = evaluate_output_quality_item(test_case, use_mock=True)

    expected_metrics = {
        "ScholarlyToneMetric",
        "ZeroAnswerFallbackMetric",
        "CrossLingualFaithfulnessMetric",
        "FaithfulnessMetric",
        "AnswerRelevancyMetric",
        "ContextPrecisionMetric",
        "ContextRecallMetric",
    }
    assert set(results.keys()) == expected_metrics

    for name, res in results.items():
        assert isinstance(res, MetricResult)
        assert res.metric_name == name
        assert isinstance(res.score, float)
        assert isinstance(res.passed, bool)
        assert isinstance(res.reason, str)


def test_metric_error_handling():
    mock_model = MagicMock()
    mock_model.generate.side_effect = RuntimeError("API Network Error")
    mock_model.use_mock = False

    metric = ScholarlyToneMetric(threshold=0.90, model=mock_model, use_mock=False)
    test_case = LLMTestCase(input="Question", actual_output="Answer")

    score = metric.measure(test_case)
    assert score == 0.0
    assert metric.is_successful() is False
    assert "LLM judge evaluation failed" in metric.reason

    res = metric.evaluate_item(test_case)
    assert res.passed is False
    assert res.score == 0.0
