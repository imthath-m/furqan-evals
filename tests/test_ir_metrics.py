"""
Unit tests for Phase 2 IR Metrics Engine (evals/src/ir_metrics.py).
Verifies TREC formatting, parsing, validation, metric calculations (Recall@10, nDCG@10, MRR),
pure Python fallback vs ranx consistency, per-query metrics, and cross-lingual summary aggregations.
"""

import math
from pathlib import Path
import pytest

try:
    from evals.src.dataset_loader import QRel, generate_synthetic_ayatec, generate_synthetic_qrels
    from evals.src.ir_metrics import (
        NDCG_AT_10_TARGET,
        RECALL_AT_10_TARGET,
        EvaluationResult,
        IRMetricEvaluator,
        compute_language_summary,
        compute_mrr,
        compute_ndcg_at_k,
        compute_per_query_metrics,
        compute_pure_python_metrics,
        compute_recall_at_k,
        format_qrels_to_trec,
        format_run_to_trec,
        normalize_qrels,
        normalize_run,
        parse_trec_qrels,
        parse_trec_run,
        validate_trec_qrels,
    )
except ImportError:
    from src.dataset_loader import QRel, generate_synthetic_ayatec, generate_synthetic_qrels
    from src.ir_metrics import (
        NDCG_AT_10_TARGET,
        RECALL_AT_10_TARGET,
        EvaluationResult,
        IRMetricEvaluator,
        compute_language_summary,
        compute_mrr,
        compute_ndcg_at_k,
        compute_per_query_metrics,
        compute_pure_python_metrics,
        compute_recall_at_k,
        format_qrels_to_trec,
        format_run_to_trec,
        normalize_qrels,
        normalize_run,
        parse_trec_qrels,
        parse_trec_run,
        validate_trec_qrels,
    )


def test_format_and_parse_qrels_trec():
    """Verify formatting qrels to TREC and parsing back yields identical dictionary."""
    qrels_input = [
        QRel(query_id="q1", doc_id="d1", relevance=1),
        QRel(query_id="q1", doc_id="d2", relevance=1),
        QRel(query_id="q2", doc_id="d3", relevance=2),
    ]
    trec_text = format_qrels_to_trec(qrels_input)

    assert "q1\t0\td1\t1" in trec_text
    assert "q1\t0\td2\t1" in trec_text
    assert "q2\t0\td3\t2" in trec_text

    parsed = parse_trec_qrels(trec_text)
    assert parsed == {
        "q1": {"d1": 1, "d2": 1},
        "q2": {"d3": 2},
    }


def test_validate_trec_qrels():
    """Verify TREC qrel validation logic."""
    valid_trec = "q1 0 d1 1\nq1 0 d2 1\nq2 0 d3 1\n"
    assert validate_trec_qrels(valid_trec) is True

    valid_3col = "q1 d1 1\nq2 d2 2\n"
    assert validate_trec_qrels(valid_3col) is True

    invalid_relevance = "q1 0 d1 high\n"
    assert validate_trec_qrels(invalid_relevance) is False

    invalid_tokens = "q1 d1\n"
    assert validate_trec_qrels(invalid_tokens) is False

    empty_str = "   \n"
    assert validate_trec_qrels(empty_str) is False


def test_format_and_parse_run_trec():
    """Verify formatting run to TREC format and parsing back."""
    run_dict = {
        "q1": {"d1": 0.95, "d2": 0.80},
        "q2": {"d3": 0.99},
    }
    trec_run = format_run_to_trec(run_dict, system_name="test_sys")
    parsed_run = parse_trec_run(trec_run)

    assert "q1" in parsed_run and "q2" in parsed_run
    assert pytest.approx(parsed_run["q1"]["d1"], abs=1e-4) == 0.95
    assert pytest.approx(parsed_run["q1"]["d2"], abs=1e-4) == 0.80
    assert pytest.approx(parsed_run["q2"]["d3"], abs=1e-4) == 0.99


def test_normalize_qrels_and_run():
    """Verify normalize_qrels and normalize_run accept various input formats."""
    # Test tuple list for qrels
    qrels_tuples = [("q1", "d1", 1), ("q1", "d2", 1)]
    norm_qrels = normalize_qrels(qrels_tuples)
    assert norm_qrels == {"q1": {"d1": 1, "d2": 1}}

    # Test doc list for run
    run_list_input = {"q1": ["d1", "d2"]}
    norm_run = normalize_run(run_list_input)
    assert norm_run["q1"]["d1"] > norm_run["q1"]["d2"]

    # Test tuple list for run
    run_tuples = [("q1", "d1", 1, 0.9), ("q1", "d2", 2, 0.7)]
    norm_run_tuples = normalize_run(run_tuples)
    assert norm_run_tuples == {"q1": {"d1": 0.9, "d2": 0.7}}


def test_metric_calculations_known_values():
    """Verify pure Python metric calculations against manual ground truth."""
    qrels_q = {"d1": 1, "d2": 1}

    # Case 1: Perfect ranking top 2
    run_perfect = {"d1": 1.0, "d2": 0.9, "d3": 0.1}
    assert compute_recall_at_k(qrels_q, run_perfect, k=10) == 1.0
    assert compute_mrr(qrels_q, run_perfect) == 1.0
    assert compute_ndcg_at_k(qrels_q, run_perfect, k=10) == 1.0

    # Case 2: Relevant doc at rank 2
    run_rank2 = {"d3": 1.0, "d1": 0.8, "d4": 0.5}
    assert compute_recall_at_k(qrels_q, run_rank2, k=10) == 0.5
    assert compute_mrr(qrels_q, run_rank2) == 0.5
    # DCG@10 for d1 at rank 2: (2^1 - 1)/log2(3) = 1 / 1.5849625 = 0.6309297
    # IDCG@10 for d1, d2 at rank 1, 2: 1/log2(2) + 1/log2(3) = 1 + 0.6309297 = 1.6309297
    expected_ndcg = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert pytest.approx(compute_ndcg_at_k(qrels_q, run_rank2, k=10), abs=1e-5) == expected_ndcg

    # Case 3: Zero relevant docs retrieved
    run_miss = {"d3": 0.9, "d4": 0.8}
    assert compute_recall_at_k(qrels_q, run_miss, k=10) == 0.0
    assert compute_mrr(qrels_q, run_miss) == 0.0
    assert compute_ndcg_at_k(qrels_q, run_miss, k=10) == 0.0


def test_zero_answer_query_metrics():
    """Verify zero-answer query handling (no relevant docs in ground truth)."""
    qrels_zero = {}  # No relevant docs
    run_empty = {}   # No retrieved docs
    assert compute_recall_at_k(qrels_zero, run_empty, k=10) == 1.0
    assert compute_mrr(qrels_zero, run_empty) == 1.0
    assert compute_ndcg_at_k(qrels_zero, run_empty, k=10) == 1.0

    run_non_empty = {"d1": 0.9}  # System retrieved doc when none exist
    assert compute_recall_at_k(qrels_zero, run_non_empty, k=10) == 0.0
    assert compute_mrr(qrels_zero, run_non_empty) == 0.0
    assert compute_ndcg_at_k(qrels_zero, run_non_empty, k=10) == 0.0


def test_ir_metric_evaluator_targets():
    """Verify IRMetricEvaluator computes overall metrics and pass/fail targets."""
    qrels = {
        "q1": {"d1": 1},
        "q2": {"d2": 1},
    }
    # Perfect run
    run_perfect = {
        "q1": {"d1": 1.0},
        "q2": {"d2": 1.0},
    }

    evaluator = IRMetricEvaluator(qrels, force_fallback=True)
    res = evaluator.evaluate(run_perfect)

    assert res.recall_at_10 == 1.0
    assert res.ndcg_at_10 == 1.0
    assert res.mrr == 1.0
    assert res.targets_met["recall@10_pass"] is True
    assert res.targets_met["ndcg@10_pass"] is True

    # Poor run below targets
    run_poor = {
        "q1": {"d99": 1.0},
        "q2": {"d99": 1.0},
    }
    res_poor = evaluator.evaluate(run_poor)
    assert res_poor.recall_at_10 == 0.0
    assert res_poor.ndcg_at_10 == 0.0
    assert res_poor.mrr == 0.0
    assert res_poor.targets_met["recall@10_pass"] is False
    assert res_poor.targets_met["ndcg@10_pass"] is False


def test_ranx_and_fallback_consistency():
    """Verify that ranx and pure Python fallback yield consistent results."""
    qrels = {
        "q1": {"d1": 1, "d2": 1},
        "q2": {"d3": 1},
    }
    run = {
        "q1": {"d1": 1.0, "d4": 0.8},
        "q2": {"d3": 0.9, "d5": 0.1},
    }

    evaluator_fallback = IRMetricEvaluator(qrels, force_fallback=True)
    res_fallback = evaluator_fallback.evaluate(run)

    evaluator_default = IRMetricEvaluator(qrels, force_fallback=False)
    res_default = evaluator_default.evaluate(run)

    # Compare fallback and default engines
    assert pytest.approx(res_fallback.recall_at_10, abs=1e-3) == res_default.recall_at_10
    assert pytest.approx(res_fallback.ndcg_at_10, abs=1e-3) == res_default.ndcg_at_10
    assert pytest.approx(res_fallback.mrr, abs=1e-3) == res_default.mrr


def test_compute_per_query_metrics():
    """Verify per-query metric helper function."""
    qrels = {
        "q1": {"d1": 1},
        "q2": {"d2": 1},
    }
    run = {
        "q1": {"d1": 1.0},
        "q2": {"d99": 1.0},
    }

    per_query = compute_per_query_metrics(qrels, run, k=10)
    assert "q1" in per_query and "q2" in per_query
    assert per_query["q1"]["recall@10"] == 1.0
    assert per_query["q2"]["recall@10"] == 0.0


def test_compute_language_summary():
    """Verify cross-lingual summary calculation across ar, en, and ta."""
    res_ar = EvaluationResult(
        recall_at_10=0.96,
        ndcg_at_10=0.90,
        mrr=0.92,
        targets_met={"recall@10_pass": True, "ndcg@10_pass": True},
        per_query={},
        engine_used="pure_python",
    )
    res_en = EvaluationResult(
        recall_at_10=0.95,
        ndcg_at_10=0.89,
        mrr=0.91,
        targets_met={"recall@10_pass": True, "ndcg@10_pass": True},
        per_query={},
        engine_used="pure_python",
    )
    res_ta = EvaluationResult(
        recall_at_10=0.94,
        ndcg_at_10=0.88,
        mrr=0.90,
        targets_met={"recall@10_pass": True, "ndcg@10_pass": True},
        per_query={},
        engine_used="pure_python",
    )

    summary_data = compute_language_summary({
        "ar": res_ar,
        "en": res_en,
        "ta": res_ta,
    })

    summary = summary_data["summary"]
    assert pytest.approx(summary["recall_at_10_avg"], abs=1e-4) == 0.95
    assert pytest.approx(summary["ndcg_at_10_avg"], abs=1e-4) == 0.89
    assert pytest.approx(summary["mrr_avg"], abs=1e-4) == 0.91
    assert summary["recall_at_10_pass"] is True
    assert summary["ndcg_at_10_pass"] is True
    assert summary["all_targets_met"] is True
    assert "ar" in summary_data["by_language"]


def test_synthetic_dataset_integration():
    """Verify evaluation on synthetic dataset generated by Phase 1 loader."""
    questions = generate_synthetic_ayatec(dev_count=40)
    qrels = generate_synthetic_qrels(questions)

    # Construct perfect run predictions from ground truth
    perfect_run = {}
    for q in questions:
        perfect_run[q.id] = {doc_id: 1.0 for doc_id in q.relevant_doc_ids}

    evaluator = IRMetricEvaluator(qrels)
    result = evaluator.evaluate(perfect_run)

    assert result.recall_at_10 > 0.90
    assert result.ndcg_at_10 > 0.80
    assert len(result.per_query) == len(questions)
