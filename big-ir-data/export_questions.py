#!/usr/bin/env python3
"""
Extract questions from a JSON file and copy them to clipboard.

Usage:
    python evals/big-ir-data/export_questions.py [path/to/questions.json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parent / "test_questions.json"


def get_question_text(item: dict | str, filename_hint: str = "") -> str:
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return str(item)

    if "en" in filename_hint and "question_en" in item:
        return item["question_en"]
    if "ta" in filename_hint and "question_ta" in item:
        return item["question_ta"]

    for key in ("question_en", "question_ta", "question_ar", "question", "text"):
        if key in item and item[key]:
            return item[key]

    for k, v in item.items():
        if k.startswith("question") and isinstance(v, str):
            return v

    return str(item)


def copy_to_clipboard(text: str) -> bool:
    try:
        subprocess.run(["pbcopy"], input=text, text=True, encoding="utf-8", check=True)
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract questions line-by-line and copy to clipboard.")
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=DEFAULT_FILE,
        help=f"Path to JSON file (default: {DEFAULT_FILE.name})",
    )
    args = parser.parse_args()

    input_path = args.file.resolve()
    if not input_path.exists():
        print(f"Error: File not found at {input_path}", file=sys.stderr)
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "questions" in data:
        items = data["questions"]
    elif isinstance(data, list):
        items = data
    else:
        print("Error: JSON format not recognized. Expected a list or a dict with 'questions' key.", file=sys.stderr)
        sys.exit(1)

    questions = [get_question_text(item, input_path.name) for item in items]
    output_text = "\n".join(questions)

    print(output_text)

    if copy_to_clipboard(output_text):
        print(f"\n[Copied {len(questions)} questions to clipboard]", file=sys.stderr)
    else:
        print("\n[Failed to copy to clipboard]", file=sys.stderr)


if __name__ == "__main__":
    main()
