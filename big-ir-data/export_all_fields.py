#!/usr/bin/env python3
"""
Extract all fields from test data questions including Arabic question,
English & Tamil translations, answer, citations, and metadata.

Usage:
    python evals/big-ir-data/export_all_fields.py [path/to/questions.json]
    python evals/big-ir-data/export_all_fields.py --format json --copy
    python evals/big-ir-data/export_all_fields.py --output extracted_data.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_FILE = Path(__file__).resolve().parent / "test_questions.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "all_fields.json"
EN_FILE = Path(__file__).resolve().parent / "test_questions_en.json"
TA_FILE = Path(__file__).resolve().parent / "test_questions_ta.json"


def load_translations_map() -> tuple[dict[str, str], dict[str, str]]:
    """Load matching question_en and question_ta from sibling json files if present."""
    en_map: dict[str, str] = {}
    ta_map: dict[str, str] = {}

    if EN_FILE.exists():
        try:
            with open(EN_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data.get("questions", []) if isinstance(data, dict) else data
                for item in items:
                    if isinstance(item, dict) and "id" in item and "question_en" in item:
                        en_map[str(item["id"])] = item["question_en"]
        except Exception:
            pass

    if TA_FILE.exists():
        try:
            with open(TA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data.get("questions", []) if isinstance(data, dict) else data
                for item in items:
                    if isinstance(item, dict) and "id" in item and "question_ta" in item:
                        ta_map[str(item["id"])] = item["question_ta"]
        except Exception:
            pass

    return en_map, ta_map


def extract_item_fields(item: dict[str, Any], en_map: dict[str, str], ta_map: dict[str, str]) -> dict[str, Any]:
    item_id = str(item.get("id", ""))
    
    # Question text in Arabic
    question_ar = item.get("question_ar") or item.get("question") or item.get("text") or ""
    
    # Translations
    question_en = item.get("question_en") or en_map.get(item_id, "")
    question_ta = item.get("question_ta") or ta_map.get(item_id, "")

    # Answer & Citations
    answer = item.get("answer") or item.get("answer_ar") or item.get("answer_text") or item.get("ground_truth") or ""
    citation = (
        item.get("citation")
        or item.get("citations")
        or item.get("relevant_doc_ids")
        or item.get("doc_ids")
        or []
    )

    # Split & Zero Answer flag
    split = item.get("split", "test")
    is_zero_answer = item.get("is_zero_answer", False)

    # Metadata & Provenance
    metadata = item.get("metadata", {})
    provenance = item.get("provenance", {})

    record: dict[str, Any] = {
        "id": item_id,
        "question_ar": question_ar,
        "question_en": question_en,
        "question_ta": question_ta,
        "answer": answer,
        "citation": citation,
        "split": split,
        "is_zero_answer": is_zero_answer,
    }

    if metadata:
        record["metadata"] = metadata
    if provenance:
        record["provenance"] = provenance

    return record


def copy_to_clipboard(text: str) -> bool:
    try:
        subprocess.run(["pbcopy"], input=text, text=True, encoding="utf-8", check=True)
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract all fields from test questions dataset.")
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=DEFAULT_FILE,
        help=f"Path to JSON file (default: {DEFAULT_FILE.name})",
    )
    parser.add_argument(
        "--format",
        choices=["json", "jsonl", "text"],
        default="json",
        help="Output format: json, jsonl, or text summary (default: json)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Save output to specified file path (default: {DEFAULT_OUTPUT.name})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save output to file automatically",
    )
    parser.add_argument(
        "--copy",
        "-c",
        action="store_true",
        help="Copy output text to system clipboard",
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
        top_metadata = {k: v for k, v in data.items() if k != "questions"}
    elif isinstance(data, list):
        items = data
        top_metadata = {}
    else:
        print("Error: JSON format not recognized. Expected a list or a dict with 'questions' key.", file=sys.stderr)
        sys.exit(1)

    en_map, ta_map = load_translations_map()
    extracted_records = [extract_item_fields(item, en_map, ta_map) for item in items if isinstance(item, dict)]

    if args.format == "json":
        output_dict = {**top_metadata, "count": len(extracted_records), "questions": extracted_records}
        output_text = json.dumps(output_dict, ensure_ascii=False, indent=2)
    elif args.format == "jsonl":
        output_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in extracted_records)
    else:  # text format
        lines = []
        for r in extracted_records:
            lines.append(f"--- ID: {r['id']} ---")
            lines.append(f"Question (AR): {r['question_ar']}")
            if r['question_en']:
                lines.append(f"Question (EN): {r['question_en']}")
            if r['question_ta']:
                lines.append(f"Question (TA): {r['question_ta']}")
            lines.append(f"Answer: {r['answer']}")
            lines.append(f"Citation: {r['citation']}")
            lines.append(f"Split: {r['split']} | Zero Answer: {r['is_zero_answer']}")
            if "metadata" in r:
                lines.append(f"Metadata: {r['metadata']}")
            lines.append("")
        output_text = "\n".join(lines)

    try:
        print(output_text)
    except BrokenPipeError:
        sys.stdout = open(os.devnull, 'w')

    if not args.no_save and args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_text)
        print(f"\n[Saved {len(extracted_records)} records to {args.output}]", file=sys.stderr)

    if args.copy:
        if copy_to_clipboard(output_text):
            print(f"\n[Copied {len(extracted_records)} records to clipboard]", file=sys.stderr)
        else:
            print("\n[Failed to copy to clipboard]", file=sys.stderr)


if __name__ == "__main__":
    main()
