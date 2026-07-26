"""
Unit tests for evals/src/translator.py
"""

import json
from pathlib import Path
import pytest

try:
    from evals.src.dataset_loader import generate_synthetic_ayatec
    from evals.src.translator import (
        build_multilingual_dev_dataset,
        load_dev_multilingual_dataset,
        mock_translate,
    )
except ImportError:
    from src.dataset_loader import generate_synthetic_ayatec
    from src.translator import (
        build_multilingual_dev_dataset,
        load_dev_multilingual_dataset,
        mock_translate,
    )



def test_mock_translate():
    """Test mock translation output for EN and TA."""
    en_res = mock_translate("سؤال", "en", "q1")
    ta_res = mock_translate("سؤال", "ta", "q1")
    assert "[EN]" in en_res
    assert "[TA]" in ta_res


def test_build_multilingual_dev_dataset(tmp_path):
    """
    Assert that Arabic, English, and Tamil each contain the same 40 Dev question IDs,
    with translation provenance present and no Train question included.
    """
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()

    out_file = processed_dir / "dev_multilingual.json"

    dataset = build_multilingual_dev_dataset(
        raw_data_dir=raw_dir,
        output_path=out_file,
        use_mock=True,
        overwrite=True,
    )

    # 1. Must contain exactly 40 Dev questions
    assert len(dataset) == 40

    # 2. Assert all items are in split "dev" and no Train questions exist
    for item in dataset:
        assert item["split"] == "dev"
        assert not item["id"].startswith("ayatec_train_")
        assert "question_ar" in item and len(item["question_ar"]) > 0
        assert "question_en" in item and len(item["question_en"]) > 0
        assert "question_ta" in item and len(item["question_ta"]) > 0

        # Provenance check
        assert "provenance" in item
        prov_en = item["provenance"]["en"]
        prov_ta = item["provenance"]["ta"]

        for prov in (prov_en, prov_ta):
            assert "translator" in prov
            assert "prompt_version" in prov
            assert "review_status" in prov
            assert "timestamp" in prov

    # 3. File exists on disk and matches returned data
    assert out_file.exists()
    with open(out_file, "r", encoding="utf-8") as f:
        on_disk = json.load(f)
    assert len(on_disk) == 40
    assert on_disk[0]["id"] == dataset[0]["id"]


def test_load_dev_multilingual_dataset_auto_gen(tmp_path):
    """Test loading or auto-generating multilingual dev dataset."""
    out_file = tmp_path / "dev_multilingual.json"
    dataset = load_dev_multilingual_dataset(file_path=out_file, auto_generate=True)
    assert len(dataset) == 40
    assert out_file.exists()


def test_build_dev_dataset_filters_out_train():
    """Explicitly verify that passing both train and dev questions filters down to dev only."""
    questions = generate_synthetic_ayatec(train_count=210, dev_count=40)
    assert len(questions) == 250  # 210 train + 40 dev

    # Pass all 250 questions to build_multilingual_dev_dataset
    dataset = build_multilingual_dev_dataset(
        dev_questions=questions,
        use_mock=True,
        overwrite=True,
    )

    # Must only contain the 40 dev questions!
    assert len(dataset) == 40
    assert all(item["split"] == "dev" for item in dataset)
    assert not any("train" in item["id"].lower() for item in dataset)
