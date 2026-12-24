"""Tests for IR evaluation metrics and end-to-end benchmark harness."""

from __future__ import annotations

from pathlib import Path

from hybrid_rag.config import Settings
from hybrid_rag.evals import (
    keyword_coverage,
    load_eval_dataset,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    run_benchmark,
)
from hybrid_rag.graph import HybridAgenticRAG
from hybrid_rag.ingest import ingest_directory


def test_ir_metrics_exact_values() -> None:
    retrieved = ["a", "a", "b", "c"]
    relevant = ["b", "d"]
    assert recall_at_k(retrieved, relevant, k=3) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5  # deduped order: [a, b, c]
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) < 1.0
    assert keyword_coverage("Use pacs.028 with original UETR.", ["pacs.028", "UETR", "missing"]) == 2 / 3


def test_golden_dataset_integrity() -> None:
    dataset = load_eval_dataset("data/eval/golden_qa.jsonl")
    assert len(dataset) == 36
    unanswerable = [item for item in dataset if item.unanswerable]
    answerable = [item for item in dataset if not item.unanswerable]
    assert len(unanswerable) == 6
    assert len(answerable) == 30
    assert all(item.relevant_doc_ids for item in answerable)
    assert all(not item.relevant_doc_ids for item in unanswerable)


def test_run_benchmark_smoke(tmp_path: Path) -> None:
    index = ingest_directory("data/corpus")
    engine = HybridAgenticRAG(index=index, settings=Settings(llm_provider="local"))
    dataset = load_eval_dataset("data/eval/golden_qa.jsonl")[:6] + [
        load_eval_dataset("data/eval/golden_qa.jsonl")[-1]
    ]
    payload = run_benchmark(engine, dataset, output_dir=tmp_path)
    assert (tmp_path / "benchmark_results.json").exists()
    assert (tmp_path / "benchmark_summary.csv").exists()
    assert len(payload["summary"]) == 4
