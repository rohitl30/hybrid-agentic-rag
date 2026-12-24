"""BM25, Dense vector, and Reciprocal Rank Fusion (RRF) hybrid retrievers."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from hybrid_rag.embeddings import EmbeddingBackend, TfidfSvdEmbeddingBackend
from hybrid_rag.schemas import DocumentChunk, RetrievalHit

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "their", "this", "to", "what", "when", "where", "which", "who", "why",
        "with", "into", "over", "under", "should", "must", "many", "much",
    }
)

# Preserve alphanumeric codes with hyphens/dots (e.g., ERR-4092, CPT-99214, pacs.028, SKU-EV-8840, 10.4)
CODE_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Tokenize text while preserving exact identifiers, reason codes, and version strings."""
    tokens: list[str] = []
    for raw in CODE_TOKEN_RE.findall(text.lower()):
        if not drop_stopwords or raw not in STOPWORDS:
            tokens.append(raw)
        # Also emit sub-parts for hyphenated codes (helps partial queries like "4092" or "8840")
        if "-" in raw or "." in raw:
            parts = [p for p in re.split(r"[-.]", raw) if p]
            if len(parts) > 1 and any(any(ch.isdigit() for ch in p) for p in parts):
                for part in parts:
                    if part not in STOPWORDS and len(part) >= 2:
                        tokens.append(part)
    return tokens


class BM25Retriever:
    """Lexical BM25Okapi retriever tuned for exact codes and domain terminology."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._tokenized = [tokenize(f"{c.text} {' '.join(c.tags)}") for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        if not self.chunks or self._bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            q_tokens = tokenize(query, drop_stopwords=False)
        if not q_tokens:
            return []

        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        order = np.argsort(-scores)[:top_k]
        max_score = float(scores[order[0]]) if len(order) > 0 and scores[order[0]] > 0 else 1.0

        hits: list[RetrievalHit] = []
        for rank, idx in enumerate(order, start=1):
            raw_score = float(scores[idx])
            if raw_score <= 0.0:
                continue
            hits.append(
                RetrievalHit(
                    chunk=self.chunks[int(idx)],
                    score=raw_score / max_score,
                    bm25_score=raw_score,
                    rank=rank,
                    retriever="bm25",
                )
            )
        return hits


class DenseRetriever:
    """Cosine-similarity vector retriever over plug-in embedding backends."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        backend: EmbeddingBackend | None = None,
    ) -> None:
        self.chunks = chunks
        self.backend = backend or TfidfSvdEmbeddingBackend()
        corpus_texts = [f"{c.text} | tags: {' '.join(c.tags)}" for c in chunks]
        self.doc_embeddings = self.backend.fit_documents(corpus_texts)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        if not self.chunks or self.doc_embeddings.shape[0] == 0:
            return []
        q_vec = self.backend.embed_queries([query])[0]
        sims = self.doc_embeddings @ q_vec
        order = np.argsort(-sims)[:top_k]

        hits: list[RetrievalHit] = []
        for rank, idx in enumerate(order, start=1):
            sim = float(sims[idx])
            hits.append(
                RetrievalHit(
                    chunk=self.chunks[int(idx)],
                    score=max(0.0, sim),
                    dense_score=sim,
                    rank=rank,
                    retriever="dense",
                )
            )
        return hits


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[RetrievalHit], float]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievalHit]:
    """Fuse multiple ranked hit lists using weighted Reciprocal Rank Fusion."""
    fused_scores: dict[str, float] = {}
    hit_map: dict[str, RetrievalHit] = {}
    bm25_map: dict[str, float] = {}
    dense_map: dict[str, float] = {}

    for hits, weight in ranked_lists:
        if weight <= 0:
            continue
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk.chunk_id
            fused_scores[cid] = fused_scores.get(cid, 0.0) + weight * (1.0 / (rrf_k + rank))
            if cid not in hit_map:
                hit_map[cid] = hit
            bm25_map[cid] = max(bm25_map.get(cid, 0.0), hit.bm25_score)
            dense_map[cid] = max(dense_map.get(cid, 0.0), hit.dense_score)

    ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    results: list[RetrievalHit] = []
    for rank, (cid, rrf_score) in enumerate(ordered, start=1):
        base = hit_map[cid]
        results.append(
            RetrievalHit(
                chunk=base.chunk,
                score=rrf_score,
                bm25_score=bm25_map.get(cid, 0.0),
                dense_score=dense_map.get(cid, 0.0),
                rrf_score=rrf_score,
                rank=rank,
                retriever="hybrid_rrf",
            )
        )
    return results


class HybridRetriever:
    """Unified retriever supporting bm25_only, dense_only, and hybrid RRF modes."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embedding_backend: EmbeddingBackend | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, backend=embedding_backend)

    def retrieve_bm25(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        return self.bm25.retrieve(query, top_k=top_k)

    def retrieve_dense(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        return self.dense.retrieve(query, top_k=top_k)

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 12,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        extra_queries: list[str] | None = None,
    ) -> list[RetrievalHit]:
        queries = [query] + [q for q in (extra_queries or []) if q.strip() and q.strip() != query]
        ranked_lists: list[tuple[list[RetrievalHit], float]] = []

        for idx, q in enumerate(queries):
            q_scale = 1.0 if idx == 0 else 0.75
            bm25_hits = self.bm25.retrieve(q, top_k=candidate_k)
            dense_hits = self.dense.retrieve(q, top_k=candidate_k)
            ranked_lists.append((bm25_hits, bm25_weight * q_scale))
            ranked_lists.append((dense_hits, dense_weight * q_scale))

        return reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, top_k=top_k)

    def evidence_score(self, query: str, hits: list[RetrievalHit]) -> float:
        """Estimate absolute evidence support (0..1) for abstention & retry decisions."""
        if not hits:
            return 0.0
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return 0.0

        top_hits = hits[:3]
        max_dense = max((h.dense_score for h in top_hits), default=0.0)
        max_bm25 = max((h.bm25_score for h in top_hits), default=0.0)
        combined_text = " ".join(f"{h.chunk.text} {' '.join(h.chunk.tags)}" for h in top_hits)
        c_tokens = set(tokenize(combined_text))
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))

        # Blend normalized lexical overlap, raw BM25 strength, and dense cosine similarity
        bm25_norm = min(1.0, max_bm25 / 12.0)
        dense_norm = max(0.0, min(1.0, max_dense))
        score = 0.45 * overlap + 0.30 * dense_norm + 0.25 * bm25_norm
        return round(float(score), 4)
