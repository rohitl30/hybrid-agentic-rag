"""Tests for tokenization, BM25, dense retrieval, RRF fusion, and reranking."""

from __future__ import annotations

from hybrid_rag.ingest import ingest_directory
from hybrid_rag.reranker import HeuristicCrossFeatureReranker
from hybrid_rag.retrievers import HybridRetriever, reciprocal_rank_fusion, tokenize


def test_tokenize_preserves_exact_codes_and_subparts() -> None:
    tokens = tokenize("FedNow failed with ERR-4092 using pacs.028 and SKU-EV-8840")
    assert "err-4092" in tokens
    assert "4092" in tokens
    assert "pacs.028" in tokens
    assert "sku-ev-8840" in tokens
    assert "8840" in tokens


def test_bm25_and_dense_retrieve_expected_docs() -> None:
    index = ingest_directory("data/corpus", chunk_size=180, chunk_overlap=35)
    retriever = HybridRetriever(index.chunks)

    bm25_hits = retriever.retrieve_bm25("ERR-4092 pacs.028", top_k=3)
    assert bm25_hits
    assert bm25_hits[0].chunk.doc_id == "fin-iso20022-01"

    dense_hits = retriever.retrieve_dense(
        "electric car winter driving distance heat pump", top_k=3
    )
    assert dense_hits
    assert dense_hits[0].chunk.doc_id == "ev-range-05"


def test_reciprocal_rank_fusion_combines_lists_and_weights() -> None:
    index = ingest_directory("data/corpus", chunk_size=180, chunk_overlap=35)
    retriever = HybridRetriever(index.chunks)
    b_hits = retriever.retrieve_bm25("SKU-EV-8840 coolant pump", top_k=5)
    d_hits = retriever.retrieve_dense("coolant pump recall replacement", top_k=5)

    fused = reciprocal_rank_fusion([(b_hits, 1.2), (d_hits, 0.8)], rrf_k=60, top_k=5)
    assert fused
    assert fused[0].chunk.doc_id == "ev-warranty-04"
    assert fused[0].rrf_score > 0
    assert fused[0].rank == 1


def test_reranker_promotes_exact_code_and_adds_doc_diversity() -> None:
    index = ingest_directory("data/corpus", chunk_size=180, chunk_overlap=35)
    retriever = HybridRetriever(index.chunks)
    candidates = retriever.retrieve_hybrid(
        "Compare NEVI 97% uptime with CHG-ERR-714 connector lockouts",
        top_k=12,
        candidate_k=12,
    )
    reranker = HeuristicCrossFeatureReranker(diversity_penalty=0.06)
    reranked = reranker.rerank(
        "Compare NEVI 97% uptime with CHG-ERR-714 connector lockouts",
        candidates,
        top_k=5,
    )
    top_docs = {h.chunk.doc_id for h in reranked}
    assert "ev-nevi-06" in top_docs
    assert "ev-charging-01" in top_docs
    assert reranked[0].rerank_score >= reranked[-1].rerank_score
