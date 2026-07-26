"""
Dataset loader for Furqan Evaluation Framework.
Provides parsers and dataclasses for:
  - QPC (Quranic Passage Corpus)
  - Sahih-Bukhari Hadiths
  - AyaTEC_v1.3 (Train: 210, Dev: 40 questions)
  - TREC QRels

Supports loading from raw files under evals/data/raw/ or generating synthetic mock datasets
when raw files are absent.
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class QPCPassage:
    id: str
    text: str
    surah: Optional[int] = None
    ayah_start: Optional[int] = None
    ayah_end: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Hadith:
    id: str
    text: str
    book: Optional[str] = None
    number: Optional[Union[str, int]] = None
    narrator: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AyaTECQuestion:
    id: str
    question_ar: str
    split: str  # "train" or "dev"
    relevant_doc_ids: List[str] = field(default_factory=list)
    is_zero_answer: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QRel:
    query_id: str
    doc_id: str
    relevance: int


def generate_synthetic_qpc(count: int = 1266) -> List[QPCPassage]:
    """Generates synthetic QPC passage data for mock execution."""
    passages = []
    for i in range(1, count + 1):
        surah_num = ((i - 1) % 114) + 1
        ayah_start = ((i - 1) % 20) + 1
        ayah_end = ayah_start + (i % 3)
        passages.append(
            QPCPassage(
                id=f"qpc_{i}",
                text=f"نص القرآني التوضيحي للمقطع رقم {i} من السورة {surah_num}",
                surah=surah_num,
                ayah_start=ayah_start,
                ayah_end=ayah_end,
                metadata={"synthetic": True},
            )
        )
    return passages


def generate_synthetic_bukhari(count: int = 2254) -> List[Hadith]:
    """Generates synthetic Sahih Bukhari Hadith data for mock execution."""
    hadiths = []
    books = ["كتاب الإيمان", "كتاب العلم", "كتاب الوضوء", "كتاب الصلاة", "كتاب الزكاة"]
    for i in range(1, count + 1):
        book_name = books[(i - 1) % len(books)]
        hadiths.append(
            Hadith(
                id=f"bukhari_{i}",
                text=f"حديث شريف رقم {i} من صحيح البخاري عن النبي صلى الله عليه وسلم في {book_name}.",
                book=book_name,
                number=i,
                narrator="عن أبي هريرة رضي الله عنه",
                metadata={"synthetic": True},
            )
        )
    return hadiths


def generate_synthetic_ayatec(
    train_count: int = 210, dev_count: int = 40
) -> List[AyaTECQuestion]:
    """
    Generates synthetic AyaTEC_v1.3 questions: 210 Train and 40 Dev questions.
    Includes zero-answer questions where relevant_doc_ids is empty and is_zero_answer=True.
    """
    questions = []

    # Train questions (210)
    for i in range(1, train_count + 1):
        q_id = f"ayatec_train_{i}"
        is_zero = (i % 10 == 0)  # Every 10th is zero-answer
        doc_ids = [] if is_zero else [f"qpc_{(i * 3) % 1266 + 1}", f"bukhari_{(i * 5) % 2254 + 1}"]
        questions.append(
            AyaTECQuestion(
                id=q_id,
                question_ar=f"سؤال تدريبي رقم {i}: ما الحكم الشرعي أو البيان في هذا الموضوع؟",
                split="train",
                relevant_doc_ids=doc_ids,
                is_zero_answer=is_zero,
                metadata={"synthetic": True, "category": "fiqh" if i % 2 == 0 else "tafsir"},
            )
        )

    # Dev questions (40)
    for i in range(1, dev_count + 1):
        q_id = f"ayatec_dev_{i}"
        is_zero = (i % 8 == 0)  # 5 zero-answer questions out of 40
        doc_ids = [] if is_zero else [f"qpc_{(i * 7) % 1266 + 1}", f"bukhari_{(i * 11) % 2254 + 1}"]
        questions.append(
            AyaTECQuestion(
                id=q_id,
                question_ar=f"سؤال تطويري رقم {i}: ما هي الآيات والأحاديث المتعلقة بهذا المسألة؟",
                split="dev",
                relevant_doc_ids=doc_ids,
                is_zero_answer=is_zero,
                metadata={"synthetic": True, "category": "aqidah" if i % 3 == 0 else "seerah"},
            )
        )

    return questions


def generate_synthetic_qrels(questions: List[AyaTECQuestion]) -> List[QRel]:
    """Generates synthetic QRels from AyaTEC question relevant doc IDs."""
    qrels = []
    for q in questions:
        for doc_id in q.relevant_doc_ids:
            qrels.append(QRel(query_id=q.id, doc_id=doc_id, relevance=1))
    return qrels


def _normalize_data_path(data_dir: Union[str, Path]) -> Path:
    path = Path(data_dir)
    if not path.is_absolute() and Path.cwd().name == "evals" and str(path).startswith("evals/"):
        path = Path(str(path)[len("evals/") :])
    return path


def load_qpc(
    data_dir: Union[str, Path] = "evals/data/raw", generate_synthetic_if_missing: bool = True
) -> List[QPCPassage]:
    """Load QPC passages from raw directory or fallback to synthetic mock data."""
    data_path = _normalize_data_path(data_dir)

    possible_files = [
        data_path / "Thematic_QPC.tsv",
        data_path / "qpc.tsv",
        data_path / "qpc.jsonl",
        data_path / "qpc.json",
    ]

    for filepath in possible_files:
        if filepath.exists():
            passages = []
            if filepath.suffix == ".tsv":
                with open(filepath, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f, delimiter="\t")
                    for row in reader:
                        passages.append(
                            QPCPassage(
                                id=row.get("id") or row.get("passage_id", ""),
                                text=row.get("text") or row.get("passage", ""),
                                surah=int(row["surah"]) if row.get("surah") and row["surah"].isdigit() else None,
                                ayah_start=int(row["ayah_start"]) if row.get("ayah_start") and row["ayah_start"].isdigit() else None,
                                ayah_end=int(row["ayah_end"]) if row.get("ayah_end") and row["ayah_end"].isdigit() else None,
                                metadata=dict(row),
                            )
                        )
            elif filepath.suffix in (".jsonl", ".json"):
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    lines = content.splitlines() if filepath.suffix == ".jsonl" else [content]
                    items = [json.loads(line) for line in lines if line.strip()]
                    if isinstance(items[0], list):
                        items = items[0]
                    for item in items:
                        passages.append(
                            QPCPassage(
                                id=str(item.get("id") or item.get("passage_id", "")),
                                text=item.get("text") or item.get("passage", ""),
                                surah=item.get("surah"),
                                ayah_start=item.get("ayah_start"),
                                ayah_end=item.get("ayah_end"),
                                metadata=item,
                            )
                        )
            if passages:
                return passages

    if generate_synthetic_if_missing:
        return generate_synthetic_qpc()
    return []


def load_bukhari(
    data_dir: Union[str, Path] = "evals/data/raw", generate_synthetic_if_missing: bool = True
) -> List[Hadith]:
    """Load Sahih Bukhari Hadiths from raw directory or fallback to synthetic mock data."""
    data_path = _normalize_data_path(data_dir)
    possible_files = [
        data_path / "Sahih_Bukhari.jsonl",
        data_path / "bukhari.jsonl",
        data_path / "bukhari.json",
    ]

    for filepath in possible_files:
        if filepath.exists():
            hadiths = []
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
                lines = content.splitlines() if filepath.suffix == ".jsonl" else [content]
                items = [json.loads(line) for line in lines if line.strip()]
                if len(items) == 1 and isinstance(items[0], list):
                    items = items[0]
                for item in items:
                    hadiths.append(
                        Hadith(
                            id=str(item.get("id") or item.get("hadith_id", "")),
                            text=item.get("text") or item.get("hadith", ""),
                            book=item.get("book"),
                            number=item.get("number"),
                            narrator=item.get("narrator"),
                            metadata=item,
                        )
                    )
            if hadiths:
                return hadiths

    if generate_synthetic_if_missing:
        return generate_synthetic_bukhari()
    return []


def load_ayatec(
    data_dir: Union[str, Path] = "evals/data/raw",
    split: Optional[str] = None,
    generate_synthetic_if_missing: bool = True,
) -> List[AyaTECQuestion]:
    """
    Load AyaTEC_v1.3 questions from raw directory or fallback to synthetic mock data.
    If split is provided ("train" or "dev"), filters questions by split.
    """
    data_path = _normalize_data_path(data_dir)
    possible_files = [
        data_path / "ayatec.json",
        data_path / "AyaTEC_v1.3" / "ayatec.json",
        data_path / "dev.json",
    ]

    questions = []
    found_file = False
    for filepath in possible_files:
        if filepath.exists():
            found_file = True
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data if isinstance(data, list) else data.get("questions", [])
                for item in items:
                    doc_ids = item.get("relevant_doc_ids", [])
                    is_zero = item.get("is_zero_answer", len(doc_ids) == 0)
                    questions.append(
                        AyaTECQuestion(
                            id=str(item.get("id") or item.get("question_id", "")),
                            question_ar=item.get("question_ar") or item.get("question", ""),
                            split=item.get("split", "dev"),
                            relevant_doc_ids=doc_ids,
                            is_zero_answer=is_zero,
                            metadata=item.get("metadata", {}),
                        )
                    )
            break

    if not found_file and generate_synthetic_if_missing:
        questions = generate_synthetic_ayatec()

    if split:
        split_lower = split.lower()
        questions = [q for q in questions if q.split.lower() == split_lower]

    return questions


def load_qrels(
    data_dir: Union[str, Path] = "evals/data/raw", generate_synthetic_if_missing: bool = True
) -> List[QRel]:
    """Load TREC QRels from raw directory or fallback to synthetic mock data."""
    data_path = _normalize_data_path(data_dir)

    possible_files = [
        data_path / "qrels.txt",
        data_path / "qrels.tsv",
        data_path / "AyaTEC_v1.3" / "qrels.txt",
    ]

    for filepath in possible_files:
        if filepath.exists():
            qrels = []
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        # TREC format: query_id iter doc_id rel
                        qrels.append(
                            QRel(
                                query_id=parts[0],
                                doc_id=parts[2],
                                relevance=int(parts[3]),
                            )
                        )
                    elif len(parts) == 3:
                        # query_id doc_id rel
                        qrels.append(
                            QRel(
                                query_id=parts[0],
                                doc_id=parts[1],
                                relevance=int(parts[2]),
                            )
                        )
            if qrels:
                return qrels

    if generate_synthetic_if_missing:
        all_questions = generate_synthetic_ayatec()
        return generate_synthetic_qrels(all_questions)
    return []
