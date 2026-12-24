"""LangGraph agentic RAG orchestration with routing, hybrid RRF, reranking, verification, and retry loop."""

from __future__ import annotations

import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from hybrid_rag.config import Settings, get_settings
from hybrid_rag.embeddings import EmbeddingBackend, build_embedding_backend
from hybrid_rag.ingest import CorpusIndex
from hybrid_rag.providers import ABSTENTION_TEXT, LLMProvider, build_llm_provider
from hybrid_rag.reranker import Reranker, build_reranker
from hybrid_rag.retrievers import HybridRetriever, tokenize
from hybrid_rag.schemas import (
    CitationVerification,
    PipelineMode,
    QueryRoute,
    RAGResponse,
    RetrievalHit,
    TraceStep,
)
from hybrid_rag.verifier import verify_citations

CODE_PATTERN = re.compile(
    r"\b(?:ERR|CHG-ERR|PR-AUTH|REF|SKU-EV|CPT|CMS|ISO|R\d{2})[-.]?[A-Z0-9-]*\d+\b|\b\d{1,2}\.\d+\b",
    re.IGNORECASE,
)

COMPARATIVE_MARKERS = re.compile(
    r"\b(compare|contrast|versus|vs\.?|difference between|how do .+ relate|how does .+ connect|both)\b",
    re.IGNORECASE,
)

# General enterprise domain acronyms/expansions (not tied to specific evaluation queries)
GENERAL_DOMAIN_EXPANSIONS: dict[str, str] = {
    "ev": "electric vehicle battery charger",
    "hipaa": "phi privacy covered entity",
    "pci": "cardholder pan encryption vault",
    "ach": "nacha settlement return code",
    "aml": "bsa suspicious activity sar",
    "kyc": "cip cdd onboarding identity",
    "rpm": "remote patient monitoring biometric",
    "oms": "order management fulfillment inventory",
    "rma": "return merchandise authorization refund",
    "chargeback": "dispute reason code fraud",
    "de-identify": "de-identification safe harbor expert determination",
    "double charge": "idempotency duplicate payment",
    "alert fatigue": "override tier warning interaction",
}


class RAGGraphState(TypedDict, total=False):
    """State passed across LangGraph nodes."""

    original_query: str
    effective_query: str
    top_k: int
    route: QueryRoute
    candidates: list[RetrievalHit]
    reranked: list[RetrievalHit]
    evidence_score: float
    answer: str
    abstained: bool
    verification: CitationVerification
    retries: int
    max_retries: int
    needs_retry: bool
    trace: list[TraceStep]


def classify_query(
    query: str,
    default_top_k: int = 5,
    corpus_vocab: frozenset[str] | None = None,
) -> QueryRoute:
    """Data-driven query router classifying intent and retrieval strategy without label leakage.

    Uses corpus vocabulary coverage to flag likely out-of-scope queries, regex detection
    for exact identifiers/codes, and clause analysis for comparative/multi-hop queries.
    """
    q_lower = query.lower()
    q_tokens = set(tokenize(query, drop_stopwords=True))

    if corpus_vocab is not None and q_tokens:
        in_vocab_ratio = len(q_tokens & corpus_vocab) / len(q_tokens)
        if in_vocab_ratio < 0.25:
            return QueryRoute(
                query_type="out_of_scope",
                top_k=default_top_k,
                bm25_weight=1.0,
                dense_weight=1.0,
                rationale=(
                    f"Only {in_vocab_ratio:.0%} of query content tokens appear in the corpus vocabulary; "
                    "routing as likely out-of-scope for strict evidence verification."
                ),
            )

    codes = CODE_PATTERN.findall(query)
    if COMPARATIVE_MARKERS.search(q_lower):
        subqueries = _decompose_comparative_query(query)
        return QueryRoute(
            query_type="multi_hop" if len(subqueries) >= 2 else "comparative",
            top_k=max(default_top_k, 5),
            bm25_weight=1.0,
            dense_weight=1.1,
            decompose_subqueries=bool(subqueries),
            subqueries=subqueries,
            rationale="Comparative/cross-document query; enabling sub-query decomposition and balanced RRF.",
        )

    if codes:
        return QueryRoute(
            query_type="exact_code",
            top_k=default_top_k,
            bm25_weight=1.45,
            dense_weight=0.85,
            rationale=f"Detected exact code(s) {codes}; boosting lexical BM25 weight in RRF.",
        )

    return QueryRoute(
        query_type="factual",
        top_k=default_top_k,
        bm25_weight=0.95,
        dense_weight=1.15,
        rationale="General factual/conceptual query; slightly favoring dense semantic retrieval in RRF.",
    )


def _decompose_comparative_query(query: str) -> list[str]:
    """Split comparative or relational questions into focused sub-queries."""
    cleaned = re.sub(
        r"^(compare|contrast|explain how|how do|how does)\s+", "", query.strip(), flags=re.IGNORECASE
    )
    cleaned = cleaned.rstrip("?")
    parts = re.split(r"\b(?:with|versus|vs\.?|and|relate to|connect to)\b", cleaned, flags=re.IGNORECASE)
    subqueries = [p.strip() for p in parts if len(tokenize(p)) >= 2]
    return subqueries[:3]


def rewrite_query_for_retry(query: str, attempt: int) -> str:
    """Expand general domain acronyms or distill core tokens on low-evidence retries."""
    q_lower = query.lower()
    expansions: list[str] = []
    for term, extra in GENERAL_DOMAIN_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(term)}\b", q_lower):
            expansions.append(extra)

    if attempt == 1 and expansions:
        return f"{query} {' '.join(expansions)}"

    # Fallback: distill core content tokens and remove conversational scaffolding
    tokens = tokenize(query, drop_stopwords=True)
    if expansions:
        tokens.extend(tokenize(" ".join(expansions), drop_stopwords=True))
    deduped = list(dict.fromkeys(tokens))
    return " ".join(deduped) if deduped else query


class HybridAgenticRAG:
    """Unified RAG engine supporting baseline modes and the full LangGraph agentic pipeline."""

    def __init__(
        self,
        index: CorpusIndex,
        settings: Settings | None = None,
        embedding_backend: EmbeddingBackend | None = None,
        llm_provider: LLMProvider | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.index = index
        self.embedding_backend = embedding_backend or build_embedding_backend(self.settings)
        self.llm_provider = llm_provider or build_llm_provider(self.settings)
        self.reranker = reranker or build_reranker(self.settings)
        self.retriever = HybridRetriever(
            chunks=index.chunks,
            embedding_backend=self.embedding_backend,
            rrf_k=self.settings.rrf_k,
        )
        vocab: set[str] = set()
        for chunk in index.chunks:
            vocab.update(tokenize(f"{chunk.text} {' '.join(chunk.tags)}", drop_stopwords=True))
        self.corpus_vocab: frozenset[str] = frozenset(vocab)
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        workflow = StateGraph(RAGGraphState)
        workflow.add_node("classify_and_route", self._node_classify_and_route)
        workflow.add_node("retrieve_hybrid", self._node_retrieve_hybrid)
        workflow.add_node("rerank", self._node_rerank)
        workflow.add_node("generate", self._node_generate)
        workflow.add_node("grade_and_verify", self._node_grade_and_verify)
        workflow.add_node("rewrite_query", self._node_rewrite_query)

        workflow.add_edge(START, "classify_and_route")
        workflow.add_edge("classify_and_route", "retrieve_hybrid")
        workflow.add_edge("retrieve_hybrid", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_edge("generate", "grade_and_verify")
        workflow.add_conditional_edges(
            "grade_and_verify",
            self._should_retry,
            {
                "rewrite": "rewrite_query",
                "done": END,
            },
        )
        workflow.add_edge("rewrite_query", "retrieve_hybrid")
        return workflow.compile()

    def _append_trace(
        self,
        state: RAGGraphState,
        node: str,
        start_ns: int,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[TraceStep]:
        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 3)
        trace = list(state.get("trace", []))
        trace.append(
            TraceStep(node=node, latency_ms=latency_ms, summary=summary, metadata=metadata or {})
        )
        return trace

    def _node_classify_and_route(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        route = classify_query(
            state["original_query"],
            default_top_k=state["top_k"],
            corpus_vocab=self.corpus_vocab,
        )
        trace = self._append_trace(
            state,
            "classify_and_route",
            t0,
            f"type={route.query_type}, top_k={route.top_k}, w_bm25={route.bm25_weight}, w_dense={route.dense_weight}",
            metadata=route.model_dump(),
        )
        return {"route": route, "trace": trace}

    def _node_retrieve_hybrid(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        route = state["route"]
        query = state["effective_query"]
        candidate_k = max(12, route.top_k * 3)
        extra = route.subqueries if route.decompose_subqueries else None
        hits = self.retriever.retrieve_hybrid(
            query=query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            bm25_weight=route.bm25_weight,
            dense_weight=route.dense_weight,
            extra_queries=extra,
        )
        evidence = self.retriever.evidence_score(state["original_query"], hits[:5])
        trace = self._append_trace(
            state,
            "retrieve_hybrid",
            t0,
            f"retrieved {len(hits)} fused candidates (evidence={evidence:.3f})",
            metadata={"candidate_count": len(hits), "evidence_score": evidence, "subqueries": extra or []},
        )
        return {"candidates": hits, "evidence_score": evidence, "trace": trace}

    def _node_rerank(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        top_k = state["route"].top_k
        reranked = self.reranker.rerank(state["effective_query"], state["candidates"], top_k=top_k)
        # Recompute evidence score after reranking
        evidence = self.retriever.evidence_score(state["original_query"], reranked)
        trace = self._append_trace(
            state,
            "rerank",
            t0,
            f"reranked top {len(reranked)} via {self.reranker.name} (evidence={evidence:.3f})",
            metadata={"top_docs": [h.chunk.doc_id for h in reranked], "evidence_score": evidence},
        )
        return {"reranked": reranked, "evidence_score": evidence, "trace": trace}

    def _node_generate(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        route = state["route"]
        hits = state["reranked"]
        evidence = state["evidence_score"]

        should_abstain = (
            route.query_type == "out_of_scope"
            or not hits
            or evidence < self.settings.min_evidence_score
        )
        if should_abstain:
            answer = ABSTENTION_TEXT
            abstained = True
            summary = f"abstained (query_type={route.query_type}, evidence={evidence:.3f})"
        else:
            max_sents = 6 if route.query_type in {"multi_hop", "comparative"} else 4
            answer = self.llm_provider.generate(
                state["original_query"], hits, max_sentences=max_sents
            )
            abstained = answer.strip().lower().startswith("i don't have sufficient grounded evidence")
            summary = f"generated answer via {self.llm_provider.name} ({len(answer)} chars)"

        trace = self._append_trace(
            state,
            "generate",
            t0,
            summary,
            metadata={"abstained": abstained, "provider": self.llm_provider.name},
        )
        return {"answer": answer, "abstained": abstained, "trace": trace}

    def _node_grade_and_verify(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        verification = verify_citations(
            answer=state["answer"],
            hits=state["reranked"],
            abstained=state["abstained"],
        )
        retries = state.get("retries", 0)
        max_retries = state.get("max_retries", self.settings.max_rewrites)
        route = state["route"]
        evidence = state["evidence_score"]

        weak_evidence = (
            route.query_type != "out_of_scope"
            and evidence < (self.settings.min_evidence_score + 0.10)
        )
        ungrounded = not verification.is_grounded
        needs_retry = (
            route.query_type != "out_of_scope"
            and retries < max_retries
            and (ungrounded or weak_evidence)
        )

        trace = self._append_trace(
            state,
            "grade_and_verify",
            t0,
            f"grounded={verification.is_grounded} ({verification.grounding_rate:.2f}), needs_retry={needs_retry}",
            metadata={
                "grounding_rate": verification.grounding_rate,
                "invalid_citations": verification.invalid_citations,
                "needs_retry": needs_retry,
            },
        )
        return {"verification": verification, "needs_retry": needs_retry, "trace": trace}

    def _node_rewrite_query(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        attempt = state.get("retries", 0) + 1
        rewritten = rewrite_query_for_retry(state["original_query"], attempt=attempt)
        trace = self._append_trace(
            state,
            "rewrite_query",
            t0,
            f"retry #{attempt}: '{rewritten[:80]}'",
            metadata={"attempt": attempt, "rewritten_query": rewritten},
        )
        return {"effective_query": rewritten, "retries": attempt, "trace": trace}

    def _should_retry(self, state: RAGGraphState) -> str:
        return "rewrite" if state.get("needs_retry") else "done"

    def run(
        self,
        query: str,
        mode: PipelineMode = "agentic_hybrid_rerank",
        top_k: int | None = None,
    ) -> RAGResponse:
        """Execute any of the 4 benchmarked RAG pipelines on a query."""
        k = top_k or self.settings.default_top_k
        t_start = time.perf_counter_ns()

        if mode == "agentic_hybrid_rerank":
            initial_state: RAGGraphState = {
                "original_query": query,
                "effective_query": query,
                "top_k": k,
                "retries": 0,
                "max_retries": self.settings.max_rewrites,
                "trace": [],
            }
            final_state = self._graph.invoke(initial_state)
            latency_ms = round((time.perf_counter_ns() - t_start) / 1_000_000, 3)
            verification: CitationVerification = final_state["verification"]
            return RAGResponse(
                query=query,
                effective_query=final_state["effective_query"],
                mode=mode,
                query_type=final_state["route"].query_type,
                answer=final_state["answer"],
                abstained=final_state["abstained"],
                confidence=final_state["evidence_score"],
                provider=self.llm_provider.name,
                embedding_backend=self.embedding_backend.name,
                citations=verification.valid_citations,
                sources=final_state["reranked"],
                verification=verification,
                retries=final_state.get("retries", 0),
                latency_ms=latency_ms,
                trace=final_state.get("trace", []),
            )

        # Non-agentic baseline modes (bm25_only, dense_only, hybrid_rrf)
        t_ret = time.perf_counter_ns()
        if mode == "bm25_only":
            hits = self.retriever.retrieve_bm25(query, top_k=k)
        elif mode == "dense_only":
            hits = self.retriever.retrieve_dense(query, top_k=k)
        elif mode == "hybrid_rrf":
            hits = self.retriever.retrieve_hybrid(query, top_k=k)
        else:
            raise ValueError(f"Unknown pipeline mode: {mode}")
        ret_ms = round((time.perf_counter_ns() - t_ret) / 1_000_000, 3)

        evidence = self.retriever.evidence_score(query, hits)
        t_gen = time.perf_counter_ns()
        # Baselines abstain only on very low evidence score (no agentic classifier/router)
        abstained = (not hits) or evidence < self.settings.min_evidence_score
        if abstained:
            answer = ABSTENTION_TEXT
        else:
            answer = self.llm_provider.generate(query, hits, max_sentences=4)
        gen_ms = round((time.perf_counter_ns() - t_gen) / 1_000_000, 3)

        verification = verify_citations(answer=answer, hits=hits, abstained=abstained)
        total_ms = round((time.perf_counter_ns() - t_start) / 1_000_000, 3)
        trace = [
            TraceStep(
                node=f"retrieve_{mode}",
                latency_ms=ret_ms,
                summary=f"retrieved {len(hits)} chunks (evidence={evidence:.3f})",
            ),
            TraceStep(
                node="generate",
                latency_ms=gen_ms,
                summary=f"{'abstained' if abstained else 'generated'} via {self.llm_provider.name}",
            ),
        ]
        return RAGResponse(
            query=query,
            effective_query=query,
            mode=mode,
            query_type="factual",
            answer=answer,
            abstained=abstained,
            confidence=evidence,
            provider=self.llm_provider.name,
            embedding_backend=self.embedding_backend.name,
            citations=verification.valid_citations,
            sources=hits,
            verification=verification,
            retries=0,
            latency_ms=total_ms,
            trace=trace,
        )
