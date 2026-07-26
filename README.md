# Furqan Evaluation Framework (`evals`)

This directory contains the MVP external evaluation benchmark for Furqan's Islamic Question-Answering RAG pipeline using the **Quran-Hadith-QA 2025 (AyaTEC_v1.3)** dataset.

## Framework Architecture

```
evals/
├── README.md                          # Architecture documentation & run instructions
├── requirements.txt                   # Dependency manifest (deepeval, ranx, openai, pytest, etc.)
├── data/
│   ├── raw/                           # Raw AyaTEC_v1.3, QPC, and Sahih Bukhari dataset files
│   └── processed/                     # Parsed Dev split & 40-question EN / TA translations
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py              # Data structures & parsers for QPC, Bukhari, AyaTEC, and TREC qrels
│   ├── translator.py                  # Fixed Dev-split translator & translation provenance (EN / TA)
│   ├── ir_metrics.py                  # IR metrics runner via ranx (Phase 2)
│   ├── custom_metrics.py              # Custom DeepEval metric classes (Phase 3)
│   ├── judge.py                       # LLM-as-a-Judge configuration (Phase 3)
│   ├── report_generator.py            # HTML & JSON report generator (Phase 4)
│   └── runner.py                      # Evaluation CLI runner (Phase 4)
├── templates/
│   └── report_template.html           # Interactive HTML report template
├── tests/
│   ├── __init__.py
│   ├── test_dataset_loader.py         # Unit tests for dataset parsers & mock fallback
│   └── test_translator_dataset.py     # Unit tests for translation engine & provenance
└── reports/                           # Output benchmark reports (JSON & HTML)
```

## Dataset Scope & Benchmark Standard

- **Base Dataset**: AyaTEC_v1.3 (Arabic MSA) comprising 210 Train and 40 Dev questions paired with 1,266 Quranic Passage Corpus (QPC) passages and 2,254 Sahih Al-Bukhari Hadiths.
- **Fixed Dev Split**: Uses exclusively the fixed 40-question Dev split. The 210 Train questions are preserved separately and excluded from evaluation runs.
- **Multilingual Views**: Original Arabic MSA questions are paired with English and Tamil translations. Translation provenance (translator/model, prompt version, review status, timestamp) is attached to every question item.
- **Fallback Synthetic Generation**: When raw dataset files are not present in `evals/data/raw/`, `dataset_loader.py` automatically generates synthetic mock data so tests and prototype runs execute deterministically.

## Evaluation Categories

1. **RAG Accuracy (Retrieval & Grounding)**
   - **Recall@10**: Target > 94.0%
   - **nDCG@10**: Target > 0.88
   - **MRR**: Mean Reciprocal Rank
   - **Context Precision & Context Recall**: Measured via `DeepEval`

2. **Output Quality (LLM-as-a-Judge via `gpt-4o`)**
   - **Islamic Scholarly Nuance & Tone**: Tone is respectful, academic, and objective.
   - **Zero-Answer Fallback Compliance**: Transparent fallback when context is insufficient.
   - **Cross-Lingual Semantic Consistency**: Preserves meaning across Arabic, English, and Tamil.
   - **Faithfulness & Answer Relevancy**: Direct relevance and context faithfulness.

*Note: Machine-verifiable citation integrity is deferred to the production Evidence Pack / `CitationVerifier` release-qualification suite.*

## Setup Instructions

1. Ensure Python 3.11+ is installed.
2. Install dependencies:
   ```bash
   pip install -r evals/requirements.txt
   ```
3. Set your OpenAI API Key (required for live translations and LLM judging):
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

## Running Unit Tests

Run pytest across all evaluation tests:
```bash
pytest evals/tests/
```

Or run individual test modules:
```bash
pytest evals/tests/test_dataset_loader.py
pytest evals/tests/test_translator_dataset.py
```
