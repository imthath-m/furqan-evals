#!/usr/bin/env python3
"""
Extract Arabic test questions from the bigIR Quran-Hadith-QA-2025 dataset.

By default this script downloads the official AyaTEC v1.3 test TSV from:
https://gitlab.com/bigirqu/quran-hadith-qa-2025

It writes a normalized JSON file containing:
  - id
  - question_ar
  - split
  - metadata

Example:
    python evals/big-ir-data/test_qa.py
    python evals/big-ir-data/test_qa.py --source /path/to/quran-hadith-qa-2025
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


REPO_URL = "https://gitlab.com/bigirqu/quran-hadith-qa-2025"
RAW_TEST_URL = (
    "https://gitlab.com/bigirqu/quran-hadith-qa-2025/-/raw/main/"
    "data/QH-QA-25_Subtask2_ayatec_v1.3_test.tsv"
)
TEST_FILE_NAME = "QH-QA-25_Subtask2_ayatec_v1.3_test.tsv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "test_questions.json"
ARABIC_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")


@dataclass(frozen=True)
class ExtractedQuestion:
    id: str
    question_ar: str
    split: str = "test"
    metadata: dict[str, str] = field(default_factory=dict)


def has_arabic(text: str) -> bool:
    return ARABIC_RE.search(text) is not None


def clean_question_text(text: str) -> str:
    """Normalize whitespace while preserving Arabic punctuation and content."""
    text = text.replace("\ufeff", "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_question_tsv(tsv_path: Path, *, require_arabic: bool = True) -> list[ExtractedQuestion]:
    """Parse a two-column AyaTEC TSV: question id, Arabic question text."""
    questions: list[ExtractedQuestion] = []

    with tsv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row_number, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue

            if len(row) < 2:
                raise ValueError(
                    f"{tsv_path}:{row_number} has {len(row)} column(s); expected at least 2."
                )

            question_id = row[0].strip()
            question_text = clean_question_text(row[1])

            if row_number == 1 and question_id.lower() in {"id", "qid", "question_id"}:
                continue

            if not question_id:
                raise ValueError(f"{tsv_path}:{row_number} is missing a question id.")
            if not question_text:
                raise ValueError(f"{tsv_path}:{row_number} is missing question text.")
            if require_arabic and not has_arabic(question_text):
                raise ValueError(
                    f"{tsv_path}:{row_number} does not look like an Arabic question: "
                    f"{question_text!r}"
                )

            questions.append(
                ExtractedQuestion(
                    id=question_id,
                    question_ar=question_text,
                    metadata={
                        "dataset": "Quran-Hadith-QA-2025",
                        "source_repo": REPO_URL,
                        "source_file": TEST_FILE_NAME,
                        "source_row": str(row_number),
                    },
                )
            )

    if not questions:
        raise ValueError(f"No test questions found in {tsv_path}.")

    seen: set[str] = set()
    duplicates: set[str] = set()
    for question in questions:
        if question.id in seen:
            duplicates.add(question.id)
        seen.add(question.id)
    if duplicates:
        duplicate_list = ", ".join(sorted(duplicates))
        raise ValueError(f"Duplicate question id(s) found: {duplicate_list}")

    return questions


def find_test_tsv(source_dir: Path) -> Path:
    """Find the official test TSV in a local clone, archive export, or data directory."""
    exact_matches = list(source_dir.rglob(TEST_FILE_NAME))
    if exact_matches:
        return exact_matches[0]

    candidates = [
        path
        for path in source_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".tsv", ".txt", ".csv"}
        and "test" in path.name.lower()
        and "ayatec" in path.name.lower()
    ]
    if candidates:
        return sorted(candidates, key=lambda path: (len(path.parts), str(path)))[0]

    raise FileNotFoundError(
        f"Could not find {TEST_FILE_NAME} or another AyaTEC test TSV under {source_dir}."
    )


def is_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in {"http", "https"}


def download_url(url: str) -> Path:
    """Download a URL to a temporary file and return its path."""
    suffix = Path(urllib.parse.urlparse(url).path).suffix or ".tsv"
    temp = tempfile.NamedTemporaryFile(prefix="qh_qa_2025_", suffix=suffix, delete=False)
    temp_path = Path(temp.name)
    temp.close()

    request = urllib.request.Request(url, headers={"User-Agent": "furqan-evals/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        temp_path.write_bytes(response.read())

    return temp_path


def resolve_source(source: str) -> Path:
    """Resolve a local path or URL to the TSV file that should be parsed."""
    if is_url(source):
        if source.rstrip("/") == REPO_URL:
            return download_url(RAW_TEST_URL)
        return download_url(source)

    source_path = Path(source).expanduser().resolve()
    if source_path.is_dir():
        return find_test_tsv(source_path)
    if source_path.is_file():
        return source_path

    raise FileNotFoundError(f"Source does not exist: {source}")


def write_questions(
    questions: Sequence[ExtractedQuestion], output_path: Path, *, output_format: str
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(question) for question in questions]

    if output_format == "json":
        payload = {
            "dataset": "Quran-Hadith-QA-2025",
            "source_repo": REPO_URL,
            "source_file": TEST_FILE_NAME,
            "split": "test",
            "count": len(rows),
            "questions": rows,
        }
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return

    if output_format == "jsonl":
        output_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return

    if output_format == "tsv":
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["id", "question_ar", "split"])
            for question in questions:
                writer.writerow([question.id, question.question_ar, question.split])
        return

    raise ValueError(f"Unsupported output format: {output_format}")


def print_summary(questions: Iterable[ExtractedQuestion], output_path: Path) -> None:
    question_list = list(questions)
    print(f"Extracted {len(question_list)} Arabic test questions.")
    print(f"Wrote {output_path}")
    if question_list:
        first = question_list[0]
        print(f"First question: {first.id}\t{first.question_ar}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract Arabic AyaTEC v1.3 test questions from Quran-Hadith-QA-2025."
    )
    parser.add_argument(
        "--source",
        default=RAW_TEST_URL,
        help=(
            "Local TSV, local repo/export directory, raw TSV URL, or the GitLab repo URL. "
            f"Defaults to {RAW_TEST_URL}"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output file path. Defaults to {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--format",
        choices=("json", "jsonl", "tsv"),
        default="json",
        help="Output format. Defaults to json.",
    )
    parser.add_argument(
        "--allow-non-arabic",
        action="store_true",
        help="Do not fail if a question does not contain Arabic script.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        tsv_path = resolve_source(args.source)
        questions = parse_question_tsv(
            tsv_path,
            require_arabic=not args.allow_non_arabic,
        )
        write_questions(questions, args.output.resolve(), output_format=args.format)
        print_summary(questions, args.output.resolve())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
