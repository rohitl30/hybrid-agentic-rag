"""Pydantic data models for ingestion, retrieval, LangGraph state, API, and evals."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

QueryType = Literal["exact_code", "factual", "comparative", "multi_hop", "out_of_scope"]
PipelineMode = Literal["bm25_only", "dense_only", "hybrid_rrf", "agentic_hybrid_rerank"]


class DocumentChunk(BaseModel):
    """A single indexed chunk with rich document metadata."""

    chunk_id: str
    doc_id: str
    title: str
    domain: str
    section: str
    effective_date: str
    version: str = "1.0"
    tags: list[str] = Field(default_factory=list)
    heading: str = ""
    text: str
    source_path: str
    token_count: int = 0

    @property
    def citation_key(self) -> str:
        return f"{self.doc_id}#{self.chunk_id.split('#')[-1]}"


class RetrievalHit(BaseModel):
    """Scored chunk returned by a retriever or reranker."""

    chunk: DocumentChunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    rank: int = 0
    retriever: str = "hybrid"


class QueryRoute(BaseModel):
    """Classification and retrieval policy selected by the routing node."""

    query_type: QueryType
    top_k: int
    bm25_weight: float
    dense_weight: float
    decompose_subqueries: bool = False
    subqueries: list[str] = Field(default_factory=list)
    rationale: str


class CitationVerification(BaseModel):
    """Verification report checking grounding of answer claims against retrieved chunks."""

    is_grounded: bool
    grounding_rate: float
    cited_chunk_ids: list[str] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    total_claims: int = 0
    supported_claims: int = 0


class TraceStep(BaseModel):
    """Single node execution trace captured during graph traversal."""

    node: str
    latency_ms: float
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGResponse(BaseModel):
    """Structured response returned by HybridAgenticRAG and the FastAPI service."""

    query: str
    effective_query: str
    mode: PipelineMode
    query_type: QueryType
    answer: str
    abstained: bool
    confidence: float
    provider: str
    embedding_backend: str
    citations: list[str] = Field(default_factory=list)
    sources: list[RetrievalHit] = Field(default_factory=list)
    verification: CitationVerification
    retries: int = 0
    latency_ms: float
    trace: list[TraceStep] = Field(default_factory=list)


class EvalItem(BaseModel):
    """Golden evaluation dataset entry."""

    id: str
    query: str
    query_type: str
    domain: str
    relevant_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    unanswerable: bool = False


class QueryEvalResult(BaseModel):
    """Per-query evaluation metrics."""

    id: str
    mode: PipelineMode
    query_type: str
    unanswerable: bool
    abstained: bool
    recall_at_5: float | None = None
    mrr: float | None = None
    ndcg_at_5: float | None = None
    citation_grounding: float
    keyword_coverage: float | None = None
    abstention_correct: float | None = None
    latency_ms: float
    retries: int = 0
    retrieved_doc_ids: list[str] = Field(default_factory=list)


class PipelineSummary(BaseModel):
    """Aggregated benchmark metrics across the golden dataset."""

    mode: PipelineMode
    num_queries: int
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    citation_grounding_rate: float
    keyword_coverage: float
    abstention_accuracy: float
    avg_retries: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float
