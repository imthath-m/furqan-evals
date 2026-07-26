"""
Translator and Multilingual Dataset Generator for Furqan Evaluation Framework.
Translates the fixed 40 Dev-split questions from Arabic into English and Tamil,
attaching detailed translation provenance.

Saves processed dataset under evals/data/processed/dev_multilingual.json.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from evals.src.dataset_loader import AyaTECQuestion, load_ayatec
except ImportError:
    from src.dataset_loader import AyaTECQuestion, load_ayatec



DEFAULT_PROMPT_VERSION = "v1.0"
TRANSLATION_PROMPT = """
Translate the following Arabic Islamic Q&A question into {target_lang_name}.
Ensure semantic accuracy, proper Islamic terminology, and neutral tone.

Arabic Question: {question_ar}

{target_lang_name} Translation:
"""


def mock_translate(text_ar: str, target_lang: str, q_id: str) -> str:
    """Mock translation generator when API key is unavailable or in mock mode."""
    if target_lang == "en":
        return f"[EN] Mock translation for question '{q_id}': What are the rulings or evidence regarding this matter?"
    elif target_lang == "ta":
        return f"[TA] Mock translation for question '{q_id}': இந்த விவகாரம் தொடர்பான சட்டங்கள் மற்றும் சான்றுகள் யாவை?"
    return text_ar


def translate_with_openai(
    question_ar: str, target_lang: str, api_key: Optional[str] = None
) -> str:
    """Translates text using OpenAI gpt-4o model if API key is provided."""
    target_lang_names = {"en": "English", "ta": "Tamil"}
    lang_name = target_lang_names.get(target_lang, target_lang)

    import openai

    client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": TRANSLATION_PROMPT.format(
                    target_lang_name=lang_name, question_ar=question_ar
                ),
            }
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def build_multilingual_dev_dataset(
    dev_questions: Optional[List[AyaTECQuestion]] = None,
    raw_data_dir: Union[str, Path] = "evals/data/raw",
    output_path: Union[str, Path] = "evals/data/processed/dev_multilingual.json",
    use_mock: bool = True,
    api_key: Optional[str] = None,
    overwrite: bool = True,
) -> List[Dict[str, Any]]:
    """
    Builds and persists the fixed 40 Dev-split multilingual dataset (AR, EN, TA)
    with translation provenance.

    Exclusively operates on the Dev split. Validates that no Train questions are included.
    """
    if dev_questions is None:
        dev_questions = load_ayatec(data_dir=raw_data_dir, split="dev")

    # Enforce dev split only!
    dev_questions = [q for q in dev_questions if q.split.lower() == "dev"]

    out_path = Path(output_path)
    if not out_path.is_absolute() and Path.cwd().name == "evals" and str(out_path).startswith("evals/"):
        out_path = Path(str(out_path)[len("evals/") :])

    if not overwrite and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    multilingual_items = []
    timestamp = datetime.now(timezone.utc).isoformat()

    has_openai_key = bool(api_key or os.environ.get("OPENAI_API_KEY"))

    for q in dev_questions:
        if not use_mock and has_openai_key:
            en_text = translate_with_openai(q.question_ar, "en", api_key=api_key)
            ta_text = translate_with_openai(q.question_ar, "ta", api_key=api_key)
            translator_name = "openai/gpt-4o"
        else:
            en_text = mock_translate(q.question_ar, "en", q.id)
            ta_text = mock_translate(q.question_ar, "ta", q.id)
            translator_name = "mock_translator"

        item = {
            "id": q.id,
            "split": "dev",
            "question_ar": q.question_ar,
            "question_en": en_text,
            "question_ta": ta_text,
            "relevant_doc_ids": q.relevant_doc_ids,
            "is_zero_answer": q.is_zero_answer,
            "metadata": q.metadata,
            "provenance": {
                "en": {
                    "translator": translator_name,
                    "prompt_version": DEFAULT_PROMPT_VERSION,
                    "review_status": "unreviewed",
                    "timestamp": timestamp,
                    "source_language": "ar",
                    "target_language": "en",
                },
                "ta": {
                    "translator": translator_name,
                    "prompt_version": DEFAULT_PROMPT_VERSION,
                    "review_status": "unreviewed",
                    "timestamp": timestamp,
                    "source_language": "ar",
                    "target_language": "ta",
                },
            },
        }
        multilingual_items.append(item)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(multilingual_items, f, ensure_ascii=False, indent=2)

    return multilingual_items


def load_dev_multilingual_dataset(
    file_path: Union[str, Path] = "evals/data/processed/dev_multilingual.json",
    raw_data_dir: Union[str, Path] = "evals/data/raw",
    auto_generate: bool = True,
) -> List[Dict[str, Any]]:
    """Loads processed dev_multilingual.json or generates it if absent."""
    path = Path(file_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    if auto_generate:
        return build_multilingual_dev_dataset(
            raw_data_dir=raw_data_dir, output_path=file_path, use_mock=True, overwrite=True
        )

    raise FileNotFoundError(f"Processed dataset file not found at {file_path}")
