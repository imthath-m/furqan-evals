# Evaluation Framework Implementation Plan for Furqan RAG Pipeline

## Summary
This plan outlines the architecture, data pipeline, metric definitions, and runner implementation for evaluating Furqan's Islamic Question-Answering RAG pipeline using the **Quran-Hadith-QA 2025 (AyaTEC_v1.3)** dataset.

The evaluation framework will assess two primary categories:
1. **RAG Accuracy (Retrieval & Grounding)**: Measuring passage retrieval performance against TREC `qrels` ground truth.
2. **Output Quality (Generation & Scholarly Rigor)**: Measuring answer relevance, factual correctness, citation integrity, scholarly nuance, zero-answer fallback compliance, and cross-lingual faithfulness using **DeepEval** with **OpenAI (`gpt-4o`)** as the LLM judge.

---

## Key Decisions & Agreed Scope

1. **Dataset & Multilingual Subset Generation**:
   - Base dataset: **AyaTEC_v1.3** (Arabic MSA) containing 210 Train + 40 Dev questions, paired with 1,266 QPC passages and 2,254 Sahih Al-Bukhari Hadiths.
   - Using a fixed seed (`seed=42`), select **50 non-overlapping random questions** for English translation and **another 50 non-overlapping random questions** for Tamil translation.
2. **Framework & Tech Stack**:
   - Location: `evals/` directory in the project repository.
   - Core Libraries: `python 3.11+`, `deepeval` (Output Quality & LLM Judge), `ranx` / `scikit-learn` (IR metrics), `openai` SDK (`gpt-4o` judge), `jinja2` (HTML reporting).
3. **Reporting**:
   - Structured output saved in `evals/reports/`: JSON datasets + standalone interactive **HTML report** renderable directly in a web browser.

---

## Evaluation Categories & Metrics

### Category 1: RAG Accuracy (Retrieval & Grounding)

| Metric | Target / Goal | Description | Evaluator |
| --- | --- | --- | --- |
| **Recall@10** | > 94.0% | Fraction of gold relevant passages present in top 10 retrieved items. | `ranx` / `trec_eval` |
| **nDCG@10** | > 0.88 | Normalized Discounted Cumulative Gain ranking quality at rank 10. | `ranx` / `trec_eval` |
| **MRR** | High score | Mean Reciprocal Rank of the first relevant passage. | `ranx` |
| **Context Precision** | > 90.0% | Proportion of retrieved contexts that are truly relevant. | `DeepEval` (`ContextPrecisionMetric`) |
| **Context Recall** | > 90.0% | Proportion of ground truth information captured in retrieved context. | `DeepEval` (`ContextRecallMetric`) |

### Category 2: Output Quality (LLM-as-a-Judge)

| Metric | Target / Goal | Description | Evaluator |
| --- | --- | --- | --- |
| **Citation Integrity & Grounding** | 100% Pass | Every claim in generated prose has a machine-verifiable citation mapping directly to the Evidence Pack. | DeepEval Custom `CitationIntegrityMetric` |
| **Islamic Scholarly Nuance & Tone** | > 90% Pass | Tone is respectful, academic, objective, and appropriate for "students of knowledge" (no speculative fatwas or ungrounded claims). | DeepEval Custom `ScholarlyToneMetric` |
| **Zero-Answer Fallback Compliance** | 100% Pass | For zero-answer questions (`passage_id == -1`), model returns clear, transparent fallback ("Insufficient evidence") without hallucinating answers. | DeepEval Custom `ZeroAnswerFallbackMetric` |
| **Cross-Lingual Faithfulness** | > 90% Pass | For English and Tamil translated queries, generated answer preserves exact factual context without translation drift. | DeepEval Custom `CrossLingualFaithfulnessMetric` |
| **Faithfulness & Answer Relevancy** | > 90% | Standard DeepEval metrics checking answer matches context and directly answers query. | `DeepEval` (`FaithfulnessMetric`, `AnswerRelevancyMetric`) |

---

## Proposed System & Directory Structure

```
evals/
├── README.md                          # Framework documentation and run instructions
├── requirements.txt                   # Dependency manifest (deepeval, ranx, openai, etc.)
├── data/
│   ├── raw/                           # Ingested Quran-Hadith-QA-2025 dataset files
│   └── processed/                     # Parsed datasets & 50 EN / 50 TA translated splits
├── src/
│   ├── dataset_loader.py              # Parsers for QPC, Sahih-Bukhari, AyaTEC, & QRels
│   ├── translator.py                  # Seeded sampling & dataset translator (EN / TA)
│   ├── ir_metrics.py                  # TREC Qrels evaluation runner via ranx
│   ├── custom_metrics.py              # Custom DeepEval metric classes (Citation, Tone, Zero-Answer, Faithfulness)
│   ├── judge.py                       # OpenAI gpt-4o LLM-as-a-Judge setup
│   ├── report_generator.py            # HTML & JSON report generator (Jinja2 template)
│   └── runner.py                      # Main benchmark execution CLI
├── templates/
│   └── report_template.html           # Dark/Light theme HTML template for report browser preview
└── reports/                           # Output directory for HTML & JSON report artifacts
```

---

## Implementation Steps

### Phase 1: Data Ingestion & Seeded Multilingual Dataset Generator
1. Download and parse `Thematic_QPC.tsv`, `Sahih_Bukhari.jsonl`, and `AyaTEC_v1.3` (Train 210, Dev 40, QRels).
2. Build `translator.py`:
   - Set fixed seed (`seed=42`).
   - Sample 50 random questions for English translation.
   - Sample 50 non-overlapping random questions for Tamil translation.
   - Cache translated test sets under `evals/data/processed/`.

### Phase 2: RAG Accuracy Metric Engine (`ranx` + TREC Qrels)
1. Convert `qrels` file into TREC format (`<query_id> 0 <doc_id> <rel>`).
2. Implement `ir_metrics.py` to accept pipeline retrieval outputs (`<query_id> <doc_id> <rank> <score>`) and compute **Recall@10**, **nDCG@10**, and **MRR**.

### Phase 3: Output Quality Metric Engine (`deepeval` + OpenAI `gpt-4o`)
1. Configure OpenAI `gpt-4o` as the LLM judge in `judge.py`.
2. Implement 4 domain DeepEval custom metrics:
   - `CitationIntegrityMetric`: Validates claim-to-source mapping.
   - `ScholarlyToneMetric`: Gathers LLM-judge feedback on tone/nuance.
   - `ZeroAnswerFallbackMetric`: Checks for exact fallback string when ground truth is `-1`.
   - `CrossLingualFaithfulnessMetric`: Verifies semantics across AR, EN, TA.

### Phase 4: HTML Report Generator & Execution CLI
1. Design modern interactive HTML template (`report_template.html`) with score cards, metric breakdown tables, and expandable question-level logs.
2. Build `runner.py` CLI supporting run options: `--dataset [train|dev|all]`, `--language [ar|en|ta|all]`, `--category [retrieval|output|all]`.

---

## Verification Plan

### Automated Tests
- `pytest evals/tests/test_dataset_loader.py`: Verify QPC, Hadith, AyaTEC, and TREC qrels parser accuracy.
- `pytest evals/tests/test_translator_sampling.py`: Assert that EN (50) and TA (50) sampled sets are non-overlapping with fixed seed=42.
- `pytest evals/tests/test_ir_metrics.py`: Verify metric computation against mock qrels and retrieval outputs.
- `pytest evals/tests/test_custom_metrics.py`: Test DeepEval custom metric evaluation logic on sample inputs.

### Manual Verification
- Run full benchmark CLI command: `python -m evals.src.runner --dataset dev --language all --output-dir evals/reports/`
- Open generated `evals/reports/report_latest.html` in browser to verify layout, summary cards, dark mode styling, and per-question score breakdown.
