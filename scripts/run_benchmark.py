"""Standalone script to build index, run 4-pipeline benchmark, and render charts."""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_rag.config import get_settings
from hybrid_rag.evals import load_eval_dataset, run_benchmark
from hybrid_rag.graph import HybridAgenticRAG
from hybrid_rag.ingest import build_or_load_index
from hybrid_rag.plots import generate_benchmark_charts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid Agentic RAG benchmark harness.")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--charts-dir", default="docs/assets")
    parser.add_argument("--force-reindex", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    index = build_or_load_index(
        corpus_dir=settings.corpus_dir,
        json_path=settings.index_path,
        sqlite_path=settings.sqlite_index_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        force_rebuild=args.force_reindex,
    )
    print(
        f"[index] {len(index)} chunks | {len(index.doc_ids)} documents | domains={index.domains}"
    )

    engine = HybridAgenticRAG(index=index, settings=settings)
    dataset = load_eval_dataset(settings.eval_dataset_path)
    print(f"[eval] Loaded {len(dataset)} golden QA items from {settings.eval_dataset_path}")

    payload = run_benchmark(
        engine=engine,
        dataset=dataset,
        top_k=settings.default_top_k,
        output_dir=args.output_dir,
    )
    charts = generate_benchmark_charts(
        results_json_path=Path(args.output_dir) / "benchmark_results.json",
        charts_dir=args.charts_dir,
    )

    print("\n=== Measured Benchmark Summary ===")
    header = (
        f"{'Mode':<24} {'R@5':>6} {'MRR':>6} {'NDCG@5':>7} "
        f"{'CiteGnd':>8} {'KwCov':>7} {'AbstAcc':>8} {'P50ms':>7} {'P95ms':>7} {'Retries':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in payload["summary"]:
        print(
            f"{row['mode']:<24} {row['recall_at_5']:>6.4f} {row['mrr']:>6.4f} "
            f"{row['ndcg_at_5']:>7.4f} {row['citation_grounding_rate']:>8.4f} "
            f"{row['keyword_coverage']:>7.4f} {row['abstention_accuracy']:>8.4f} "
            f"{row['p50_latency_ms']:>7.2f} {row['p95_latency_ms']:>7.2f} {row['avg_retries']:>8.2f}"
        )

    print("\n[charts] Saved:", [str(c) for c in charts])


if __name__ == "__main__":
    main()
