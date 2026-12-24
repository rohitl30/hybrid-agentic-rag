"""Tests for LangGraph routing, abstention, citation verification, and retry loops."""

from __future__ import annotations

from hybrid_rag.config import Settings
from hybrid_rag.graph import HybridAgenticRAG, classify_query
from hybrid_rag.ingest import ingest_directory
from hybrid_rag.providers import LLMProvider
from hybrid_rag.retrievers import tokenize
from hybrid_rag.schemas import RetrievalHit
from hybrid_rag.verifier import verify_citations


class FlakyCitationProvider(LLMProvider):
    """Returns an ungrounded hallucinated citation on the first call, grounded on retry."""

    def __init__(self) -> None:
        self.name = "mock_flaky"
        self.calls = 0

    def generate(self, query: str, hits: list[RetrievalHit], max_sentences: int = 4) -> str:
        self.calls += 1
        if self.calls == 1:
            return "- This invented statement has no real evidence backing it. [fake-doc#c99]"
        cid = hits[0].chunk.chunk_id
        snippet = hits[0].chunk.text.split(": ", 1)[-1].split(".")[0]
        return f"- {snippet}. [{cid}]"


def test_classify_query_routes_correctly() -> None:
    index = ingest_directory("data/corpus")
    vocab = frozenset(t for c in index.chunks for t in tokenize(f"{c.text} {' '.join(c.tags)}"))

    r_code = classify_query("What causes fault CHG-ERR-714?", corpus_vocab=vocab)
    assert r_code.query_type == "exact_code"
    assert r_code.bm25_weight > r_code.dense_weight

    r_multi = classify_query(
        "Compare PCI DSS v4.0.1 vaulting with HIPAA BAA requirements", corpus_vocab=vocab
    )
    assert r_multi.query_type in {"multi_hop", "comparative"}
    assert r_multi.decompose_subqueries

    r_oos = classify_query(
        "Which recipe steps bake sourdough croissants with laminated butter?", corpus_vocab=vocab
    )
    assert r_oos.query_type == "out_of_scope"


def test_abstention_on_out_of_scope_query() -> None:
    index = ingest_directory("data/corpus")
    engine = HybridAgenticRAG(index=index, settings=Settings(llm_provider="local"))
    resp = engine.run("Which recipe steps bake sourdough croissants with laminated butter?")
    assert resp.abstained is True
    assert resp.verification.is_grounded is True


def test_verify_citations_flags_invalid_and_unsupported_claims() -> None:
    index = ingest_directory("data/corpus")
    hit = RetrievalHit(chunk=index.chunks[0], score=0.9, rank=1)
    bad = verify_citations(
        "- Unrelated text about penguins and glaciers dancing. [missing-id#c01]",
        hits=[hit],
        abstained=False,
    )
    assert bad.is_grounded is False
    assert bad.invalid_citations == ["missing-id#c01"]
    assert bad.grounding_rate == 0.0


def test_langgraph_retry_loop_recovers_from_ungrounded_generation() -> None:
    index = ingest_directory("data/corpus")
    provider = FlakyCitationProvider()
    engine = HybridAgenticRAG(
        index=index,
        settings=Settings(max_rewrites=2),
        llm_provider=provider,
    )
    resp = engine.run("What should operations do after ERR-4092 timeout?", mode="agentic_hybrid_rerank")
    assert provider.calls >= 2
    assert resp.retries >= 1
    assert resp.verification.is_grounded is True
    trace_nodes = [step.node for step in resp.trace]
    assert "rewrite_query" in trace_nodes
    assert "grade_and_verify" in trace_nodes
