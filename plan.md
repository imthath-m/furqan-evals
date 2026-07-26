# MVP External Evaluation Framework Plan for Furqan RAG Pipeline

## Summary
This plan outlines the architecture, data pipeline, metric definitions, and runner implementation for an **MVP external benchmark** of Furqan's Islamic Question-Answering RAG pipeline using the **Quran-Hadith-QA 2025 (AyaTEC_v1.3)** dataset.

The evaluation framework will assess two primary categories:
1. **RAG Accuracy (Retrieval & Grounding)**: Measuring passage retrieval performance against TREC `qrels` ground truth.
2. **Output Quality (Generation & Scholarly Rigor)**: Measuring answer relevance, faithfulness to the retrieved benchmark context, scholarly nuance, zero-answer fallback compliance, and cross-lingual semantic consistency using **DeepEval** with **OpenAI (`gpt-4o`)** as the LLM judge.

This is deliberately separate from Furqan's v1 release-qualification suite. It does **not** satisfy the PRD requirement for a scholar-reviewed multilingual gold set, nor does it certify production citation integrity. Those require the production evidence-pack and citation-verification flow, which is not ready for this MVP benchmark.

---

## Key Decisions & Agreed Scope

1. **Dataset & MVP Language Scope**:
   - Base dataset: **AyaTEC_v1.3** (Arabic MSA) containing 210 Train + 40 Dev questions, paired with 1,266 QPC passages and 2,254 Sahih Al-Bukhari Hadiths.
   - Use the fixed **40-question Dev split only**. Retain the original Arabic questions and translate all 40 questions into English and Tamil.
   - The MVP languages are Arabic, English, and Tamil. Urdu and Malayalam are deferred to the v1 multilingual-gold evaluation suite.
   - Store translation provenance (translator or model, model/version if applicable, prompt/version, and review status) with each translated question. Translations are benchmark artifacts only; they are not corpus renditions.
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
| **Context Precision** | > 90.0% | Proportion of retrieved benchmark contexts that are truly relevant. | `DeepEval` (`ContextPrecisionMetric`) |
| **Context Recall** | > 90.0% | Proportion of benchmark ground-truth information captured in retrieved context. | `DeepEval` (`ContextRecallMetric`) |

### Category 2: Output Quality (LLM-as-a-Judge)

| Metric | Target / Goal | Description | Evaluator |
| --- | --- | --- | --- |
| **Islamic Scholarly Nuance & Tone** | > 90% Pass | Tone is respectful, academic, objective, and appropriate for "students of knowledge" (no speculative fatwas or ungrounded claims). | DeepEval Custom `ScholarlyToneMetric` |
| **Zero-Answer Fallback Compliance** | 100% Pass | For benchmark zero-answer questions, the response clearly states that evidence is insufficient and does not invent an answer. | DeepEval Custom `ZeroAnswerFallbackMetric` |
| **Cross-Lingual Semantic Consistency** | > 90% Pass | For the Arabic source question and its English/Tamil translations, answers preserve the same benchmark-supported meaning without translation drift. | DeepEval Custom `CrossLingualFaithfulnessMetric` |
| **Faithfulness & Answer Relevancy** | > 90% | LLM judge checks that the answer is faithful to retrieved benchmark context and directly answers the question in its requested language. | `DeepEval` (`FaithfulnessMetric`, `AnswerRelevancyMetric`) |

**Deferred safety gate:** machine-verifiable citation integrity is intentionally out of scope for this MVP. It must be implemented later as a deterministic test of Furqan's production Evidence Pack and `CitationVerifier`; it must not be replaced by an LLM-judge score.

---

## Proposed System & Directory Structure

```
evals/
├── README.md                          # Framework documentation and run instructions
├── requirements.txt                   # Dependency manifest (deepeval, ranx, openai, etc.)
├── data/
│   ├── raw/                           # Ingested Quran-Hadith-QA-2025 dataset files
│   └── processed/                     # Parsed Dev split & complete 40-question EN / TA translations
├── src/
│   ├── dataset_loader.py              # Parsers for QPC, Sahih-Bukhari, AyaTEC, & QRels
│   ├── translator.py                  # Fixed Dev-split translator & translation provenance (EN / TA)
│   ├── ir_metrics.py                  # TREC Qrels evaluation runner via ranx
│   ├── custom_metrics.py              # Custom DeepEval metric classes (Tone, Zero-Answer, Cross-Lingual Semantics)
│   ├── judge.py                       # OpenAI gpt-4o LLM-as-a-Judge setup
│   ├── report_generator.py            # HTML & JSON report generator (Jinja2 template)
│   └── runner.py                      # Main benchmark execution CLI
├── templates/
│   └── report_template.html           # Dark/Light theme HTML template for report browser preview
└── reports/                           # Output directory for HTML & JSON report artifacts
```

---

## Implementation Steps

### Phase 1: Data Ingestion & Fixed MVP Multilingual Dataset Generator
1. Download and parse `Thematic_QPC.tsv`, `Sahih_Bukhari.jsonl`, and `AyaTEC_v1.3` (Train 210, Dev 40, QRels).
2. Build `translator.py`:
   - Select the entire fixed 40-question Dev split; never sample from Train.
   - Translate the same 40 Dev questions into English and Tamil.
   - Persist translations and their provenance under `evals/data/processed/`.
   - Treat the Arabic, English, and Tamil variants as three language views of the same 40 benchmark questions.

### Phase 2: RAG Accuracy Metric Engine (`ranx` + TREC Qrels)
1. Convert `qrels` file into TREC format (`<query_id> 0 <doc_id> <rel>`).
2. Implement `ir_metrics.py` to accept pipeline retrieval outputs (`<query_id> <doc_id> <rank> <score>`) and compute **Recall@10**, **nDCG@10**, and **MRR**.

### Phase 3: Output Quality Metric Engine (`deepeval` + OpenAI `gpt-4o`)
1. Configure OpenAI `gpt-4o` as the LLM judge in `judge.py`.
2. Use the LLM judge only for answer semantics in the query language and across the three language views; do not use it to certify citation integrity.
3. Implement 3 domain DeepEval custom metrics:
   - `ScholarlyToneMetric`: Gathers LLM-judge feedback on tone/nuance.
   - `ZeroAnswerFallbackMetric`: Checks that benchmark zero-answer responses are transparent and do not fabricate an answer.
   - `CrossLingualFaithfulnessMetric`: Verifies semantic consistency across Arabic, English, and Tamil answers.
4. Record judge model, prompt version, evaluation timestamp, and per-item reasoning/score in the JSON report for reproducibility.

### Phase 4: HTML Report Generator & Execution CLI
1. Design modern interactive HTML template (`report_template.html`) with score cards, metric breakdown tables, and expandable question-level logs.
2. Build `runner.py` CLI supporting run options: `--dataset dev`, `--language [ar|en|ta|all]`, `--category [retrieval|output|all]`.

---

## Verification Plan

### Automated Tests
- `pytest evals/tests/test_dataset_loader.py`: Verify QPC, Hadith, AyaTEC, and TREC qrels parser accuracy.
- `pytest evals/tests/test_translator_dataset.py`: Assert that Arabic, English, and Tamil each contain the same 40 Dev question IDs, with translation provenance present and no Train question included.
- `pytest evals/tests/test_ir_metrics.py`: Verify metric computation against mock qrels and retrieval outputs.
- `pytest evals/tests/test_custom_metrics.py`: Test tone, transparent zero-answer, and Arabic/English/Tamil semantic-consistency evaluation logic on sample inputs.

### Manual Verification
- Run full benchmark CLI command: `python -m evals.src.runner --dataset dev --language all --output-dir evals/reports/`
- Open generated `evals/reports/report_latest.html` in browser to verify layout, summary cards, dark mode styling, and per-question score breakdown.
- Confirm the report is labelled **MVP external benchmark** and does not claim v1 PRD release qualification or production citation-integrity certification.
