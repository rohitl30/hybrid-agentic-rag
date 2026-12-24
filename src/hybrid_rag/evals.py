"""Automated evaluation and benchmarking harness comparing 4 RAG pipelines."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hybrid_rag.graph import HybridAgenticRAG
from hybrid_rag.schemas import EvalItem, PipelineMode, PipelineSummary, QueryEvalResult

BENCHMARK_MODES: tuple[PipelineMode, ...] = (
    "bm25_only",
    "dense_only",
    "hybrid_rrf",
    "agentic_hybrid_rerank",
)


def load_eval_dataset(path: str | Path) -> list[EvalItem]:
    """Load golden QA evaluation items from a JSONL file."""
    items: list[EvalItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(EvalItem.model_validate_json(line))
    return items


def _dedupe_doc_ids(doc_ids: list[str]) -> list[str]:
    """Preserve rank order while deduplicating document IDs for doc-level IR metrics."""
    seen: set[str] = set()
    ordered: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    return ordered


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_docs = set(_dedupe_doc_ids(retrieved_doc_ids)[:k])
    rel = set(relevant_doc_ids)
    return len(top_docs & rel) / len(rel)


def reciprocal_rank(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    if not relevant_doc_ids:
        return 0.0
    rel = set(relevant_doc_ids)
    for rank, doc_id in enumerate(_dedupe_doc_ids(retrieved_doc_ids), start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    if not relevant_doc_ids:
        return 0.0
    rel = set(relevant_doc_ids)
    ranked_unique = _dedupe_doc_ids(retrieved_doc_ids)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_unique, start=1):
        if doc_id in rel:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(k, len(rel))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 0.0
    ans_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_lower)
    return hits / len(expected_keywords)


def evaluate_pipeline(
    engine: HybridAgenticRAG,
    dataset: list[EvalItem],
    mode: PipelineMode,
    top_k: int = 5,
) -> tuple[PipelineSummary, list[QueryEvalResult]]:
    """Run one pipeline mode across the full golden dataset and compute aggregated metrics."""
    per_query: list[QueryEvalResult] = []
    # Warm-up run on first query to avoid one-time JIT/graph compile distortion in latency metrics
    if dataset:
        _ = engine.run(dataset[0].query, mode=mode, top_k=top_k)

    for item in dataset:
        resp = engine.run(item.query, mode=mode, top_k=top_k)
        ret_docs = [h.chunk.doc_id for h in resp.sources]

        if item.unanswerable:
            res = QueryEvalResult(
                id=item.id,
                mode=mode,
                query_type=item.query_type,
                unanswerable=True,
                abstained=resp.abstained,
                citation_grounding=resp.verification.grounding_rate,
                abstention_correct=1.0 if resp.abstained else 0.0,
                latency_ms=resp.latency_ms,
                retries=resp.retries,
                retrieved_doc_ids=ret_docs,
            )
        else:
            r5 = recall_at_k(ret_docs, item.relevant_doc_ids, k=top_k)
            mrr = reciprocal_rank(ret_docs, item.relevant_doc_ids)
            ndcg = ndcg_at_k(ret_docs, item.relevant_doc_ids, k=top_k)
            kw = keyword_coverage(resp.answer, item.expected_keywords) if not resp.abstained else 0.0
            res = QueryEvalResult(
                id=item.id,
                mode=mode,
                query_type=item.query_type,
                unanswerable=False,
                abstained=resp.abstained,
                recall_at_5=round(r5, 4),
                mrr=round(mrr, 4),
                ndcg_at_5=round(ndcg, 4),
                citation_grounding=round(resp.verification.grounding_rate, 4),
                keyword_coverage=round(kw, 4),
                abstention_correct=0.0 if resp.abstained else 1.0,
                latency_ms=resp.latency_ms,
                retries=resp.retries,
                retrieved_doc_ids=ret_docs,
            )
        per_query.append(res)

    answerable = [r for r in per_query if not r.unanswerable]
    latencies = [r.latency_ms for r in per_query]

    summary = PipelineSummary(
        mode=mode,
        num_queries=len(per_query),
        recall_at_5=round(float(np.mean([r.recall_at_5 for r in answerable])), 4),
        mrr=round(float(np.mean([r.mrr for r in answerable])), 4),
        ndcg_at_5=round(float(np.mean([r.ndcg_at_5 for r in answerable])), 4),
        citation_grounding_rate=round(float(np.mean([r.citation_grounding for r in per_query])), 4),
        keyword_coverage=round(float(np.mean([r.keyword_coverage for r in answerable])), 4),
        abstention_accuracy=round(
            float(np.mean([r.abstention_correct for r in per_query if r.abstention_correct is not None])),
            4,
        ),
        avg_retries=round(float(np.mean([r.retries for r in per_query])), 4),
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 3),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 3),
        mean_latency_ms=round(float(np.mean(latencies)), 3),
    )
    return summary, per_query


def compute_slice_breakdown(per_query: list[QueryEvalResult]) -> dict[str, dict[str, float]]:
    """Aggregate Recall@5, MRR, and Keyword Coverage by query type slice."""
    df = pd.DataFrame([r.model_dump() for r in per_query])
    breakdown: dict[str, dict[str, float]] = {}
    for (mode, qtype), grp in df.groupby(["mode", "query_type"]):
        key = f"{mode}::{qtype}"
        entry: dict[str, float] = {"count": float(len(grp))}
        if qtype == "out_of_scope":
            entry["abstention_accuracy"] = round(float(grp["abstention_correct"].mean()), 4)
        else:
            entry["recall_at_5"] = round(float(grp["recall_at_5"].mean()), 4)
            entry["mrr"] = round(float(grp["mrr"].mean()), 4)
            entry["keyword_coverage"] = round(float(grp["keyword_coverage"].mean()), 4)
        breakdown[key] = entry
    return breakdown


def run_benchmark(
    engine: HybridAgenticRAG,
    dataset: list[EvalItem],
    modes: tuple[PipelineMode, ...] = BENCHMARK_MODES,
    top_k: int = 5,
    output_dir: str | Path = "results",
) -> dict[str, Any]:
    """Execute full multi-pipeline benchmark and save JSON + CSV artifacts."""
    summaries: list[PipelineSummary] = []
    all_details: list[QueryEvalResult] = []

    for mode in modes:
        summary, details = evaluate_pipeline(engine, dataset, mode=mode, top_k=top_k)
        summaries.append(summary)
        all_details.extend(details)

    slices = compute_slice_breakdown(all_details)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "metadata": {
            "num_queries": len(dataset),
            "answerable_queries": sum(1 for item in dataset if not item.unanswerable),
            "unanswerable_queries": sum(1 for item in dataset if item.unanswerable),
            "num_chunks": len(engine.index),
            "num_docs": len(engine.index.doc_ids),
            "domains": engine.index.domains,
            "llm_provider": engine.llm_provider.name,
            "embedding_backend": engine.embedding_backend.name,
            "reranker_backend": engine.reranker.name,
            "top_k": top_k,
            "min_evidence_score": engine.settings.min_evidence_score,
        },
        "summary": [s.model_dump() for s in summaries],
        "slice_breakdown": slices,
        "per_query": [r.model_dump() for r in all_details],
    }

    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out_dir / "benchmark_summary.csv"
    pd.DataFrame([s.model_dump() for s in summaries]).to_csv(csv_path, index=False)

    return payload
