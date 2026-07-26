"""
Unit tests for Report Generator (Phase 4).
"""

import json
from pathlib import Path
import tempfile
import pytest

try:
    from evals.src.report_generator import (
        export_json_report,
        generate_report,
        get_template_path,
        render_html_report,
    )
except ImportError:
    from src.report_generator import (
        export_json_report,
        generate_report,
        get_template_path,
        render_html_report,
    )


@pytest.fixture
def sample_results():
    return {
        "metadata": {
            "dataset": "dev",
            "dataset_name": "AyaTEC_v1.3",
            "language_option": "all",
            "languages_evaluated": ["ar", "en", "ta"],
            "category_option": "all",
            "timestamp": "2026-07-26T12:00:00Z",
            "is_mock": True,
            "judge_model": "gpt-4o (mock)",
            "prompt_version": "v1.0",
            "total_questions": 40,
            "total_evaluations": 120,
            "disclaimer": "MVP External Benchmark (AyaTEC_v1.3 Dev Split)",
        },
        "summary": {
            "overall_status": "PASS",
            "retrieval": {
                "recall_at_10": {"score": 0.95, "target": 0.94, "passed": True},
                "ndcg_at_10": {"score": 0.90, "target": 0.88, "passed": True},
                "mrr": {"score": 0.92, "target": 0.0, "passed": True},
                "context_precision": {"score": 0.95, "target": 0.90, "passed": True},
                "context_recall": {"score": 0.95, "target": 0.90, "passed": True},
            },
            "output": {
                "scholarly_tone": {"score": 0.95, "target": 0.90, "passed": True},
                "zero_answer_fallback": {"score": 1.0, "target": 1.0, "passed": True},
                "cross_lingual_faithfulness": {"score": 0.93, "target": 0.90, "passed": True},
                "faithfulness": {"score": 0.94, "target": 0.90, "passed": True},
                "answer_relevancy": {"score": 0.95, "target": 0.90, "passed": True},
            },
        },
        "question_logs": [
            {
                "question_id": "q1",
                "language": "ar",
                "question_text": "ما حكم الصلاة في السفر؟",
                "is_zero_answer": False,
                "actual_output": "صلاة المسافر قصر وإتمام وفق الشروط الشرعية.",
                "retrieved_doc_ids": ["qpc_1", "qpc_2"],
                "retrieved_contexts": ["مقطع توضيحي عن الصلاة في السفر."],
                "metrics": {
                    "ScholarlyToneMetric": {
                        "score": 0.95,
                        "threshold": 0.9,
                        "passed": True,
                        "reason": "Academic tone verified.",
                    }
                },
                "passed": True,
            }
        ],
    }


def test_get_template_path():
    path = get_template_path()
    assert path.exists()
    assert path.name == "report_template.html"


def test_render_html_report(sample_results):
    html_out = render_html_report(sample_results)
    assert "<!DOCTYPE html>" in html_out
    assert "MVP External Benchmark (AyaTEC_v1.3 Dev Split)" in html_out
    assert "Furqan QA RAG Benchmark Report" in html_out
    assert "Recall @ 10" in html_out
    assert "Scholarly Tone" in html_out
    assert "q1" in html_out
    assert "ما حكم الصلاة في السفر؟" in html_out


def test_export_json_report(sample_results):
    with tempfile.TemporaryDirectory() as tmp_dir:
        json_file = Path(tmp_dir) / "test_report.json"
        out_path = export_json_report(sample_results, json_file)

        assert out_path.exists()
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["metadata"]["dataset_name"] == "AyaTEC_v1.3"
        assert len(data["question_logs"]) == 1


def test_generate_report(sample_results):
    with tempfile.TemporaryDirectory() as tmp_dir:
        latest_html, latest_json = generate_report(sample_results, output_dir=tmp_dir)

        assert latest_html.exists()
        assert latest_json.exists()
        assert latest_html.name == "report_latest.html"
        assert latest_json.name == "report_latest.json"

        # Check timestamped files created alongside latest files
        all_htmls = list(Path(tmp_dir).glob("report_*.html"))
        all_jsons = list(Path(tmp_dir).glob("report_*.json"))
        assert len(all_htmls) == 2  # report_latest.html + report_<timestamp>.html
        assert len(all_jsons) == 2  # report_latest.json + report_<timestamp>.json

        with open(latest_html, "r", encoding="utf-8") as f:
            html_content = f.read()
        assert "MVP External Benchmark (AyaTEC_v1.3 Dev Split)" in html_content

        with open(latest_json, "r", encoding="utf-8") as f:
            json_content = json.load(f)
        assert json_content["summary"]["overall_status"] == "PASS"
