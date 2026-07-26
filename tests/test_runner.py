"""
Unit tests for Benchmark Runner CLI (Phase 4).
"""

from pathlib import Path
import tempfile
import pytest

try:
    from evals.src.runner import main, run_benchmark
except ImportError:
    from src.runner import main, run_benchmark


def test_run_benchmark_all_languages_and_categories():
    with tempfile.TemporaryDirectory() as tmp_dir:
        results = run_benchmark(
            dataset="dev",
            language="all",
            category="all",
            output_dir=tmp_dir,
            use_mock=True,
        )

        assert "metadata" in results
        assert "summary" in results
        assert "question_logs" in results

        meta = results["metadata"]
        assert meta["dataset"] == "dev"
        assert meta["is_mock"] is True
        assert set(meta["languages_evaluated"]) == {"ar", "en", "ta"}
        assert meta["disclaimer"] == "MVP External Benchmark (AyaTEC_v1.3 Dev Split)"

        summary = results["summary"]
        assert summary["overall_status"] in ["PASS", "FAIL"]
        assert "retrieval" in summary
        assert "output" in summary
        assert "recall_at_10" in summary["retrieval"]
        assert "scholarly_tone" in summary["output"]

        # Check question logs
        logs = results["question_logs"]
        assert len(logs) == 40 * 3  # 40 Dev questions * 3 languages

        # Check output report files generated
        tmp_path = Path(tmp_dir)
        assert (tmp_path / "report_latest.html").exists()
        assert (tmp_path / "report_latest.json").exists()


def test_run_benchmark_single_language_retrieval_only():
    with tempfile.TemporaryDirectory() as tmp_dir:
        results = run_benchmark(
            dataset="dev",
            language="ar",
            category="retrieval",
            output_dir=tmp_dir,
            use_mock=True,
        )

        meta = results["metadata"]
        assert meta["languages_evaluated"] == ["ar"]
        assert meta["category_option"] == "retrieval"

        summary = results["summary"]
        assert summary["retrieval"] is not None
        assert summary["output"] is None

        # Check question logs for AR only
        logs = results["question_logs"]
        assert len(logs) == 40
        assert all(item["language"] == "ar" for item in logs)


def test_run_benchmark_output_category_only():
    with tempfile.TemporaryDirectory() as tmp_dir:
        results = run_benchmark(
            dataset="dev",
            language="en",
            category="output",
            output_dir=tmp_dir,
            use_mock=True,
        )

        summary = results["summary"]
        assert summary["retrieval"] is None
        assert summary["output"] is not None
        assert "scholarly_tone" in summary["output"]

        logs = results["question_logs"]
        assert len(logs) == 40
        assert all(item["language"] == "en" for item in logs)


def test_cli_main_execution(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_args = [
            "runner.py",
            "--dataset",
            "dev",
            "--language",
            "ar",
            "--category",
            "all",
            "--mock",
            "--output-dir",
            tmp_dir,
        ]
        monkeypatch.setattr("sys.argv", test_args)

        # Run main function
        main()

        # Assert reports created
        out_path = Path(tmp_dir)
        assert (out_path / "report_latest.html").exists()
        assert (out_path / "report_latest.json").exists()
