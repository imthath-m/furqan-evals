"""
IR Metrics Engine for Furqan Evaluation Framework (Phase 2).
Computes retrieval accuracy metrics against TREC qrels:
  - Recall@10 (Target > 0.94)
  - nDCG@10 (Target > 0.88)
  - MRR (Mean Reciprocal Rank)

Supports ranx library with a robust pure-Python fallback implementation.
Includes utilities for TREC qrels formatting, validation, per-query analysis,
and cross-lingual summary aggregations.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

try:
    from evals.src.dataset_loader import QRel
except ImportError:
    from src.dataset_loader import QRel

# Set default cache dir for ir_datasets before importing ranx to prevent permission errors in restricted environments
_cache_dir = Path(__file__).parent.parent / ".cache" / "ir_datasets"
try:
    _cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("IR_DATASETS_HOME", str(_cache_dir))
except Exception:
    pass

# Try importing ranx safely
_RANX_AVAILABLE = False
try:
    import ranx  # type: ignore
    _RANX_AVAILABLE = True
except Exception:
    _RANX_AVAILABLE = False


# Metric targets as specified in plan.md
RECALL_AT_10_TARGET = 0.94
NDCG_AT_10_TARGET = 0.88


QRelInput = Union[
    List[QRel],
    Dict[str, Dict[str, int]],
    List[Tuple[str, str, int]],
    str,
    Path,
]

RunInput = Union[
    Dict[str, Dict[str, float]],
    Dict[str, List[str]],
    List[Tuple[str, str, float]],
    List[Tuple[str, str, int, float]],
    str,
    Path,
]


@dataclass
class QueryMetrics:
    query_id: str
    recall_at_10: float
    ndcg_at_10: float
    mrr: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "recall@10": self.recall_at_10,
            "ndcg@10": self.ndcg_at_10,
            "mrr": self.mrr,
        }


@dataclass
class EvaluationResult:
    recall_at_10: float
    ndcg_at_10: float
    mrr: float
    targets_met: Dict[str, bool]
    per_query: Dict[str, Dict[str, float]]
    engine_used: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recall@10": self.recall_at_10,
            "ndcg@10": self.ndcg_at_10,
            "mrr": self.mrr,
            "targets_met": self.targets_met,
            "engine_used": self.engine_used,
            "per_query": self.per_query,
        }


# --- Formatting and Validation Utilities ---


def format_qrels_to_trec(
    qrels: Union[List[QRel], Dict[str, Dict[str, int]], List[Tuple[str, str, int]]]
) -> str:
    """
    Format qrels into TREC format (<query_id> 0 <doc_id> <relevance>).
    """
    normalized = normalize_qrels(qrels)
    lines = []
    for qid in sorted(normalized.keys()):
        for doc_id in sorted(normalized[qid].keys()):
            rel = normalized[qid][doc_id]
            lines.append(f"{qid}\t0\t{doc_id}\t{rel}")
    return "\n".join(lines) + ("\n" if lines else "")


def parse_trec_qrels(trec_content: str) -> Dict[str, Dict[str, int]]:
    """
    Parse TREC formatted qrel string or file content into a dict mapping:
    query_id -> {doc_id: relevance_int}
    """
    qrels: Dict[str, Dict[str, int]] = {}
    for line in trec_content.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4:
            qid, _, doc_id, rel_str = parts[0], parts[1], parts[2], parts[3]
        elif len(parts) == 3:
            qid, doc_id, rel_str = parts[0], parts[1], parts[2]
        else:
            raise ValueError(f"Invalid TREC qrel line format: '{line}'")

        try:
            rel = int(rel_str)
        except ValueError:
            raise ValueError(f"Invalid non-integer relevance '{rel_str}' in line: '{line}'")

        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][doc_id] = rel

    return qrels


def validate_trec_qrels(trec_content: str) -> bool:
    """
    Validate that trec_content is non-empty and adheres to TREC qrels format.
    Returns True if valid, False otherwise.
    """
    if not isinstance(trec_content, str) or not trec_content.strip():
        return False
    lines = [line.strip() for line in trec_content.strip().splitlines() if line.strip() and not line.startswith("#")]
    if not lines:
        return False

    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            return False
        rel_str = parts[3] if len(parts) >= 4 else parts[2]
        try:
            int(rel_str)
        except ValueError:
            return False
    return True


def format_run_to_trec(
    run: Dict[str, Dict[str, float]], system_name: str = "furqan_rag"
) -> str:
    """
    Format predictions into TREC run format (<query_id> Q0 <doc_id> <rank> <score> <system_name>).
    """
    lines = []
    for qid in sorted(run.keys()):
        # Sort docs by score descending, doc_id ascending
        ranked = sorted(run[qid].items(), key=lambda x: (-x[1], x[0]))
        for rank, (doc_id, score) in enumerate(ranked, start=1):
            lines.append(f"{qid}\tQ0\t{doc_id}\t{rank}\t{score:.6f}\t{system_name}")
    return "\n".join(lines) + ("\n" if lines else "")


def parse_trec_run(trec_content: str) -> Dict[str, Dict[str, float]]:
    """
    Parse TREC run format string into query_id -> {doc_id: score_float}.
    """
    run: Dict[str, Dict[str, float]] = {}
    for line in trec_content.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 5:
            # qid Q0 doc_id rank score system
            qid, doc_id, score_str = parts[0], parts[2], parts[4]
        elif len(parts) == 4:
            # qid doc_id rank score
            qid, doc_id, score_str = parts[0], parts[1], parts[3]
        elif len(parts) == 3:
            # qid doc_id score
            qid, doc_id, score_str = parts[0], parts[1], parts[2]
        else:
            raise ValueError(f"Invalid TREC run line format: '{line}'")

        try:
            score = float(score_str)
        except ValueError:
            raise ValueError(f"Invalid non-float score '{score_str}' in line: '{line}'")

        if qid not in run:
            run[qid] = {}
        run[qid][doc_id] = score
    return run


# --- Normalization Utilities ---


def normalize_qrels(qrels: QRelInput) -> Dict[str, Dict[str, int]]:
    """
    Normalize various qrel input forms into Dict[query_id, Dict[doc_id, relevance_int]].
    """
    if isinstance(qrels, dict):
        return {
            str(qid): {str(doc_id): int(rel) for doc_id, rel in doc_map.items()}
            for qid, doc_map in qrels.items()
        }
    elif isinstance(qrels, list):
        out: Dict[str, Dict[str, int]] = {}
        for item in qrels:
            if isinstance(item, QRel):
                qid, doc_id, rel = item.query_id, item.doc_id, item.relevance
            elif isinstance(item, (tuple, list)) and len(item) >= 3:
                qid, doc_id, rel = str(item[0]), str(item[1]), int(item[2])
            else:
                raise ValueError(f"Unsupported QRel list item format: {item}")

            if qid not in out:
                out[qid] = {}
            out[qid][doc_id] = rel
        return out
    elif isinstance(qrels, (str, Path)):
        path = Path(qrels)
        if path.exists() and path.is_file():
            content = path.read_text(encoding="utf-8")
        else:
            content = str(qrels)
        return parse_trec_qrels(content)
    else:
        raise TypeError(f"Unsupported qrels type: {type(qrels)}")


def normalize_run(run: RunInput) -> Dict[str, Dict[str, float]]:
    """
    Normalize various run input forms into Dict[query_id, Dict[doc_id, score_float]].
    """
    if isinstance(run, dict):
        out: Dict[str, Dict[str, float]] = {}
        for qid, val in run.items():
            qid_str = str(qid)
            if isinstance(val, dict):
                out[qid_str] = {str(doc_id): float(score) for doc_id, score in val.items()}
            elif isinstance(val, (list, tuple)):
                # List of doc_ids ordered by rank 1..N
                out[qid_str] = {}
                n = len(val)
                for idx, doc_id in enumerate(val):
                    out[qid_str][str(doc_id)] = float(n - idx)
            else:
                raise ValueError(f"Unsupported run dict value for query '{qid}': {type(val)}")
        return out
    elif isinstance(run, list):
        out = {}
        for item in run:
            if isinstance(item, (tuple, list)):
                if len(item) == 4:
                    # (query_id, doc_id, rank, score)
                    qid, doc_id, _, score = str(item[0]), str(item[1]), item[2], float(item[3])
                elif len(item) == 3:
                    # (query_id, doc_id, score)
                    qid, doc_id, score = str(item[0]), str(item[1]), float(item[2])
                else:
                    raise ValueError(f"Unsupported run tuple item: {item}")
                if qid not in out:
                    out[qid] = {}
                out[qid][doc_id] = score
            else:
                raise ValueError(f"Unsupported run list item format: {item}")
        return out
    elif isinstance(run, (str, Path)):
        path = Path(run)
        if path.exists() and path.is_file():
            content = path.read_text(encoding="utf-8")
        else:
            content = str(run)
        return parse_trec_run(content)
    else:
        raise TypeError(f"Unsupported run type: {type(run)}")


# --- Pure Python Metric Calculation Engine ---


def compute_recall_at_k(
    qrels_q: Dict[str, int], run_q: Dict[str, float], k: int = 10
) -> float:
    """
    Compute Recall@K for a single query.
    """
    rel_docs = {doc for doc, rel in qrels_q.items() if rel > 0}
    num_rel = len(rel_docs)

    if num_rel == 0:
        # Zero-answer query: if system retrieved no docs, recall is 1.0 else 0.0
        return 1.0 if not run_q else 0.0

    if not run_q:
        return 0.0

    ranked_docs = [
        doc for doc, _ in sorted(run_q.items(), key=lambda x: (-x[1], x[0]))
    ][:k]
    hits = len(set(ranked_docs) & rel_docs)
    return hits / num_rel


def compute_mrr(
    qrels_q: Dict[str, int], run_q: Dict[str, float], k: Optional[int] = None
) -> float:
    """
    Compute Mean Reciprocal Rank (MRR) for a single query.
    """
    rel_docs = {doc for doc, rel in qrels_q.items() if rel > 0}
    if not rel_docs:
        return 1.0 if not run_q else 0.0

    if not run_q:
        return 0.0

    ranked_docs = [
        doc for doc, _ in sorted(run_q.items(), key=lambda x: (-x[1], x[0]))
    ]
    if k is not None:
        ranked_docs = ranked_docs[:k]

    for rank, doc in enumerate(ranked_docs, start=1):
        if doc in rel_docs:
            return 1.0 / rank

    return 0.0


def compute_ndcg_at_k(
    qrels_q: Dict[str, int], run_q: Dict[str, float], k: int = 10
) -> float:
    """
    Compute nDCG@K for a single query.
    """
    # Calculate DCG@K
    if not run_q:
        dcg = 0.0
    else:
        top_k_docs = [
            doc for doc, _ in sorted(run_q.items(), key=lambda x: (-x[1], x[0]))
        ][:k]
        dcg = 0.0
        for i, doc in enumerate(top_k_docs):
            rel = qrels_q.get(doc, 0)
            if rel > 0:
                dcg += (2**rel - 1) / math.log2(i + 2)

    # Calculate IDCG@K
    ideal_rels = sorted([rel for rel in qrels_q.values() if rel > 0], reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal_rels))

    if idcg == 0.0:
        return 1.0 if not run_q else 0.0

    return dcg / idcg


def compute_pure_python_metrics(
    qrels_dict: Dict[str, Dict[str, int]],
    run_dict: Dict[str, Dict[str, float]],
    k: int = 10,
) -> EvaluationResult:
    """
    Compute aggregate and per-query IR metrics using pure Python implementation.
    """
    all_qids = sorted(set(qrels_dict.keys()) | set(run_dict.keys()))
    per_query: Dict[str, Dict[str, float]] = {}

    total_recall = 0.0
    total_ndcg = 0.0
    total_mrr = 0.0
    count = len(all_qids)

    if count == 0:
        return EvaluationResult(
            recall_at_10=0.0,
            ndcg_at_10=0.0,
            mrr=0.0,
            targets_met={
                "recall@10_pass": False,
                "ndcg@10_pass": False,
            },
            per_query={},
            engine_used="pure_python",
        )

    for qid in all_qids:
        qrels_q = qrels_dict.get(qid, {})
        run_q = run_dict.get(qid, {})

        rec = compute_recall_at_k(qrels_q, run_q, k=k)
        ndcg = compute_ndcg_at_k(qrels_q, run_q, k=k)
        mrr = compute_mrr(qrels_q, run_q, k=None)

        per_query[qid] = {
            f"recall@{k}": rec,
            f"ndcg@{k}": ndcg,
            "mrr": mrr,
        }

        total_recall += rec
        total_ndcg += ndcg
        total_mrr += mrr

    mean_recall = total_recall / count
    mean_ndcg = total_ndcg / count
    mean_mrr = total_mrr / count

    targets_met = {
        "recall@10_pass": mean_recall >= RECALL_AT_10_TARGET,
        "ndcg@10_pass": mean_ndcg >= NDCG_AT_10_TARGET,
    }

    return EvaluationResult(
        recall_at_10=mean_recall,
        ndcg_at_10=mean_ndcg,
        mrr=mean_mrr,
        targets_met=targets_met,
        per_query=per_query,
        engine_used="pure_python",
    )


# --- IRMetricEvaluator Class ---


class IRMetricEvaluator:
    """
    Evaluator for IR metrics (Recall@10, nDCG@10, MRR).
    Uses `ranx` library for computation, with automatic fallback to pure Python if `ranx` fails.
    """

    def __init__(
        self,
        qrels: QRelInput,
        k: int = 10,
        force_fallback: bool = False,
    ):
        self.qrels_dict = normalize_qrels(qrels)
        self.k = k
        self.force_fallback = force_fallback

    def evaluate(self, run: RunInput) -> EvaluationResult:
        """
        Evaluate retrieval predictions against qrels.
        """
        run_dict = normalize_run(run)

        if _RANX_AVAILABLE and not self.force_fallback:
            try:
                return self._evaluate_ranx(run_dict)
            except Exception:
                # Fallback on any ranx execution error
                return compute_pure_python_metrics(self.qrels_dict, run_dict, k=self.k)
        else:
            return compute_pure_python_metrics(self.qrels_dict, run_dict, k=self.k)

    def _evaluate_ranx(self, run_dict: Dict[str, Dict[str, float]]) -> EvaluationResult:
        """
        Private method to evaluate using ranx library.
        """
        qrels_obj = ranx.Qrels(self.qrels_dict)
        run_obj = ranx.Run(run_dict)

        metrics = [f"recall@{self.k}", f"ndcg@{self.k}", "mrr"]
        results = ranx.evaluate(
            qrels_obj,
            run_obj,
            metrics=metrics,
            return_dict=True,
            make_unseen_queries_equal_to_zero=True,
        )

        mean_recall = float(results.get(f"recall@{self.k}", 0.0))
        mean_ndcg = float(results.get(f"ndcg@{self.k}", 0.0))
        mean_mrr = float(results.get("mrr", 0.0))

        # Per-query calculation using pure python for consistency in reporting
        per_query_res = compute_pure_python_metrics(self.qrels_dict, run_dict, k=self.k)

        targets_met = {
            "recall@10_pass": mean_recall >= RECALL_AT_10_TARGET,
            "ndcg@10_pass": mean_ndcg >= NDCG_AT_10_TARGET,
        }

        return EvaluationResult(
            recall_at_10=mean_recall,
            ndcg_at_10=mean_ndcg,
            mrr=mean_mrr,
            targets_met=targets_met,
            per_query=per_query_res.per_query,
            engine_used="ranx",
        )


# --- Helper Functions for Per-Query and Cross-Lingual Aggregations ---


def compute_per_query_metrics(
    qrels: QRelInput, run: RunInput, k: int = 10
) -> Dict[str, Dict[str, float]]:
    """
    Helper function to compute per-query metrics.
    """
    qrels_dict = normalize_qrels(qrels)
    run_dict = normalize_run(run)
    res = compute_pure_python_metrics(qrels_dict, run_dict, k=k)
    return res.per_query


def compute_language_summary(
    results_by_language: Dict[str, Union[EvaluationResult, Dict[str, Any]]]
) -> Dict[str, Any]:
    """
    Summarizes aggregated IR metrics across language variants (e.g. 'ar', 'en', 'ta').
    """
    by_lang: Dict[str, Dict[str, Any]] = {}
    recall_sum = 0.0
    ndcg_sum = 0.0
    mrr_sum = 0.0
    count = len(results_by_language)

    for lang, res in results_by_language.items():
        if isinstance(res, EvaluationResult):
            res_dict = res.to_dict()
        else:
            res_dict = res

        by_lang[lang] = res_dict
        recall_sum += res_dict.get("recall@10", 0.0)
        ndcg_sum += res_dict.get("ndcg@10", 0.0)
        mrr_sum += res_dict.get("mrr", 0.0)

    if count > 0:
        recall_avg = recall_sum / count
        ndcg_avg = ndcg_sum / count
        mrr_avg = mrr_sum / count
    else:
        recall_avg = ndcg_avg = mrr_avg = 0.0

    recall_pass = recall_avg >= RECALL_AT_10_TARGET
    ndcg_pass = ndcg_avg >= NDCG_AT_10_TARGET

    summary = {
        "recall_at_10_avg": recall_avg,
        "ndcg_at_10_avg": ndcg_avg,
        "mrr_avg": mrr_avg,
        "recall_at_10_target": RECALL_AT_10_TARGET,
        "ndcg_at_10_target": NDCG_AT_10_TARGET,
        "recall_at_10_pass": recall_pass,
        "ndcg_at_10_pass": ndcg_pass,
        "all_targets_met": recall_pass and ndcg_pass,
    }

    return {
        "summary": summary,
        "by_language": by_lang,
    }


def evaluate_retrieval(
    qrels: QRelInput, run: RunInput, k: int = 10, force_fallback: bool = False
) -> EvaluationResult:
    """
    Convenience function to evaluate retrieval predictions against qrels.
    """
    evaluator = IRMetricEvaluator(qrels, k=k, force_fallback=force_fallback)
    return evaluator.evaluate(run)

