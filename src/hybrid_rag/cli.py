"""Command-line entry point for ingesting, querying, benchmarking, and serving."""

from __future__ import annotations

import argparse
import json

from hybrid_rag.config import get_settings
from hybrid_rag.evals import load_eval_dataset, run_benchmark
from hybrid_rag.graph import HybridAgenticRAG
from hybrid_rag.ingest import build_or_load_index
from hybrid_rag.plots import generate_benchmark_charts


def main() -> None:
    parser = argparse.ArgumentParser(prog="hybrid-rag", description="Hybrid Agentic RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Build persistent JSON and SQLite chunk indexes")
    p_ingest.add_argument("--force", action="store_true", help="Rebuild index from scratch")

    p_query = sub.add_parser("query", help="Run a single query against the RAG pipeline")
    p_query.add_argument("question", type=str)
    p_query.add_argument(
        "--mode",
        choices=["bm25_only", "dense_only", "hybrid_rrf", "agentic_hybrid_rerank"],
        default="agentic_hybrid_rerank",
    )
    p_query.add_argument("--top-k", type=int, default=5)

    p_bench = sub.add_parser("benchmark", help="Run full 4-pipeline evaluation and generate charts")
    p_bench.add_argument("--output-dir", default="results")
    p_bench.add_argument("--charts-dir", default="docs/assets")

    args = parser.parse_args()
    settings = get_settings()

    if args.command == "ingest":
        idx = build_or_load_index(
            corpus_dir=settings.corpus_dir,
            json_path=settings.index_path,
            sqlite_path=settings.sqlite_index_path,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            force_rebuild=args.force,
        )
        print(f"Indexed {len(idx)} chunks from {len(idx.doc_ids)} documents across {idx.domains}")
        return

    idx = build_or_load_index(
        corpus_dir=settings.corpus_dir,
        json_path=settings.index_path,
        sqlite_path=settings.sqlite_index_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    engine = HybridAgenticRAG(index=idx, settings=settings)

    if args.command == "query":
        resp = engine.run(args.question, mode=args.mode, top_k=args.top_k)
        print(json.dumps(resp.model_dump(), indent=2))
        return

    if args.command == "benchmark":
        dataset = load_eval_dataset(settings.eval_dataset_path)
        payload = run_benchmark(engine, dataset, top_k=settings.default_top_k, output_dir=args.output_dir)
        charts = generate_benchmark_charts(
            results_json_path=f"{args.output_dir}/benchmark_results.json",
            charts_dir=args.charts_dir,
        )
        print(json.dumps(payload["summary"], indent=2))
        print(f"Generated charts: {[str(c) for c in charts]}")


if __name__ == "__main__":
    main()
