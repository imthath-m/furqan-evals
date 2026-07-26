"""
Unit tests for evals/src/dataset_loader.py
"""

import json
from pathlib import Path
import pytest

try:
    from evals.src.dataset_loader import (
        AyaTECQuestion,
        Hadith,
        QPCPassage,
        QRel,
        load_ayatec,
        load_bukhari,
        load_qpc,
        load_qrels,
    )
except ImportError:
    from src.dataset_loader import (
        AyaTECQuestion,
        Hadith,
        QPCPassage,
        QRel,
        load_ayatec,
        load_bukhari,
        load_qpc,
        load_qrels,
    )



def test_synthetic_qpc_fallback(tmp_path):
    """Test that synthetic QPC fallback generates expected count when raw dir is empty."""
    passages = load_qpc(data_dir=tmp_path)
    assert len(passages) == 1266
    assert isinstance(passages[0], QPCPassage)
    assert passages[0].id == "qpc_1"
    assert passages[0].surah is not None


def test_synthetic_bukhari_fallback(tmp_path):
    """Test that synthetic Bukhari fallback generates expected count when raw dir is empty."""
    hadiths = load_bukhari(data_dir=tmp_path)
    assert len(hadiths) == 2254
    assert isinstance(hadiths[0], Hadith)
    assert hadiths[0].id == "bukhari_1"


def test_synthetic_ayatec_fallback(tmp_path):
    """Test that synthetic AyaTEC generates 210 Train and 40 Dev questions."""
    all_questions = load_ayatec(data_dir=tmp_path)
    assert len(all_questions) == 250

    dev_questions = load_ayatec(data_dir=tmp_path, split="dev")
    assert len(dev_questions) == 40
    assert all(q.split == "dev" for q in dev_questions)

    train_questions = load_ayatec(data_dir=tmp_path, split="train")
    assert len(train_questions) == 210
    assert all(q.split == "train" for q in train_questions)


def test_synthetic_ayatec_zero_answer(tmp_path):
    """Test that synthetic AyaTEC dataset includes zero-answer questions."""
    dev_questions = load_ayatec(data_dir=tmp_path, split="dev")
    zero_answer_dev = [q for q in dev_questions if q.is_zero_answer]
    assert len(zero_answer_dev) > 0
    assert all(len(q.relevant_doc_ids) == 0 for q in zero_answer_dev)


def test_synthetic_qrels_fallback(tmp_path):
    """Test synthetic QRels generation."""
    qrels = load_qrels(data_dir=tmp_path)
    assert len(qrels) > 0
    assert isinstance(qrels[0], QRel)
    assert qrels[0].relevance == 1


def test_load_qpc_from_tsv(tmp_path):
    """Test loading QPC passages from a TSV file."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    tsv_file = raw_dir / "Thematic_QPC.tsv"
    tsv_file.write_text(
        "id\ttext\tsurah\tayah_start\tayah_end\n"
        "qpc_custom_1\tنص آية اختبارية\t2\t255\t255\n",
        encoding="utf-8",
    )

    passages = load_qpc(data_dir=raw_dir)
    assert len(passages) == 1
    assert passages[0].id == "qpc_custom_1"
    assert passages[0].surah == 2
    assert passages[0].ayah_start == 255


def test_load_bukhari_from_jsonl(tmp_path):
    """Test loading Bukhari Hadiths from a JSONL file."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    jsonl_file = raw_dir / "Sahih_Bukhari.jsonl"
    jsonl_content = json.dumps({
        "id": "bukhari_custom_1",
        "text": "حديث اختباري",
        "book": "كتاب الإيمان",
        "number": 1,
        "narrator": "عمر بن الخطاب",
    }) + "\n"
    jsonl_file.write_text(jsonl_content, encoding="utf-8")

    hadiths = load_bukhari(data_dir=raw_dir)
    assert len(hadiths) == 1
    assert hadiths[0].id == "bukhari_custom_1"
    assert hadiths[0].book == "كتاب الإيمان"


def test_load_ayatec_from_json(tmp_path):
    """Test loading AyaTEC questions from JSON file."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    json_file = raw_dir / "ayatec.json"
    data = [
        {
            "id": "dev_q1",
            "question_ar": "سؤال اختبار",
            "split": "dev",
            "relevant_doc_ids": ["qpc_1"],
            "is_zero_answer": False,
        },
        {
            "id": "train_q1",
            "question_ar": "سؤال تدريب",
            "split": "train",
            "relevant_doc_ids": [],
            "is_zero_answer": True,
        },
    ]
    json_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    dev_qs = load_ayatec(data_dir=raw_dir, split="dev")
    assert len(dev_qs) == 1
    assert dev_qs[0].id == "dev_q1"

    train_qs = load_ayatec(data_dir=raw_dir, split="train")
    assert len(train_qs) == 1
    assert train_qs[0].id == "train_q1"
    assert train_qs[0].is_zero_answer is True


def test_load_qrels_from_txt(tmp_path):
    """Test loading TREC qrels from text file."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    qrels_file = raw_dir / "qrels.txt"
    qrels_file.write_text("dev_q1 0 qpc_1 1\n", encoding="utf-8")

    qrels = load_qrels(data_dir=raw_dir)
    assert len(qrels) == 1
    assert qrels[0].query_id == "dev_q1"
    assert qrels[0].doc_id == "qpc_1"
    assert qrels[0].relevance == 1
