"""FastAPI production serving layer for Hybrid Agentic RAG."""

from __future__ import annotations

import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hybrid_rag.config import Settings, get_settings
from hybrid_rag.graph import HybridAgenticRAG
from hybrid_rag.ingest import CorpusIndex, build_or_load_index
from hybrid_rag.schemas import PipelineMode, RAGResponse


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    mode: PipelineMode = "agentic_hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)


class IngestRequest(BaseModel):
    corpus_dir: str | None = None
    force_rebuild: bool = True


class ServiceMetrics:
    """Thread-safe in-memory telemetry for /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.total_queries = 0
        self.abstentions = 0
        self.total_latency_ms = 0.0
        self.total_retries = 0
        self.by_mode: Counter[str] = Counter()
        self.by_query_type: Counter[str] = Counter()

    def record(self, resp: RAGResponse) -> None:
        with self._lock:
            self.total_queries += 1
            self.total_latency_ms += resp.latency_ms
            self.total_retries += resp.retries
            if resp.abstained:
                self.abstentions += 1
            self.by_mode[resp.mode] += 1
            self.by_query_type[resp.query_type] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_ms = self.total_latency_ms / self.total_queries if self.total_queries else 0.0
            abst_rate = self.abstentions / self.total_queries if self.total_queries else 0.0
            return {
                "uptime_seconds": round(time.time() - self.started_at, 2),
                "total_queries": self.total_queries,
                "abstentions": self.abstentions,
                "abstention_rate": round(abst_rate, 4),
                "avg_latency_ms": round(avg_ms, 3),
                "total_retries": self.total_retries,
                "queries_by_mode": dict(self.by_mode),
                "queries_by_type": dict(self.by_query_type),
            }


def create_app(
    settings: Settings | None = None,
    index: CorpusIndex | None = None,
) -> FastAPI:
    """Application factory enabling isolated unit testing with custom indexes/settings."""
    cfg = settings or get_settings()
    metrics = ServiceMetrics()
    state: dict[str, Any] = {}

    def _init_engine(custom_index: CorpusIndex | None = None) -> HybridAgenticRAG:
        idx = custom_index or build_or_load_index(
            corpus_dir=cfg.corpus_dir,
            json_path=cfg.index_path,
            sqlite_path=cfg.sqlite_index_path,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        return HybridAgenticRAG(index=idx, settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state["engine"] = _init_engine(index)
        yield

    app = FastAPI(
        title="Hybrid Agentic RAG API",
        version="0.1.0",
        description=(
            "LangGraph-orchestrated Hybrid RAG API combining BM25 + dense vector retrieval "
            "via Reciprocal Rank Fusion, cross-feature reranking, citation grounding checks, "
            "and adaptive query rewriting."
        ),
        lifespan=lifespan,
    )

    def _get_engine() -> HybridAgenticRAG:
        if "engine" not in state:
            state["engine"] = _init_engine(index)
        return state["engine"]

    @app.get("/health")
    def health() -> dict[str, Any]:
        engine = _get_engine()
        return {
            "status": "ok",
            "chunks_indexed": len(engine.index),
            "documents_indexed": len(engine.index.doc_ids),
            "domains": engine.index.domains,
            "provider": engine.llm_provider.name,
            "embedding_backend": engine.embedding_backend.name,
            "reranker_backend": engine.reranker.name,
        }

    @app.post("/query", response_model=RAGResponse)
    def query_endpoint(payload: QueryRequest) -> RAGResponse:
        engine = _get_engine()
        resp = engine.run(query=payload.query, mode=payload.mode, top_k=payload.top_k)
        metrics.record(resp)
        return resp

    @app.post("/ingest")
    def ingest_endpoint(payload: IngestRequest) -> dict[str, Any]:
        target_dir = Path(payload.corpus_dir) if payload.corpus_dir else cfg.corpus_dir
        if not target_dir.exists():
            raise HTTPException(status_code=404, detail=f"Corpus directory not found: {target_dir}")
        new_index = build_or_load_index(
            corpus_dir=target_dir,
            json_path=cfg.index_path,
            sqlite_path=cfg.sqlite_index_path,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            force_rebuild=payload.force_rebuild,
        )
        state["engine"] = _init_engine(new_index)
        return {
            "status": "reindexed",
            "corpus_dir": str(target_dir).replace("\\", "/"),
            "chunks_indexed": len(new_index),
            "documents_indexed": len(new_index.doc_ids),
            "domains": new_index.domains,
        }

    @app.get("/metrics")
    def metrics_endpoint() -> dict[str, Any]:
        engine = _get_engine()
        snap = metrics.snapshot()
        snap["chunks_indexed"] = len(engine.index)
        snap["documents_indexed"] = len(engine.index.doc_ids)
        return snap

    return app


app = create_app()
