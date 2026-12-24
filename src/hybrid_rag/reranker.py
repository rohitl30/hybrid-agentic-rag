"""Cross-feature reranker with optional HuggingFace cross-encoder adapter."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from hybrid_rag.retrievers import tokenize
from hybrid_rag.schemas import RetrievalHit

if TYPE_CHECKING:
    from hybrid_rag.config import Settings

EXACT_CODE_RE = re.compile(r"\b[A-Za-z]{1,6}[-.]?\d{2,5}(?:[-.][A-Za-z0-9]+)?\b|\b\d+\.\d+\b")


class Reranker(ABC):
    """Abstract reranker interface."""

    name: str

    @abstractmethod
    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        """Score and re-order candidate retrieval hits."""


class HeuristicCrossFeatureReranker(Reranker):
    """Fast CPU cross-feature reranker combining lexical, phrase, code, and dense signals.

    Features:
    - Normalized RRF base score
    - Query token coverage inside chunk text
    - Exact identifier / error-code / numeric-code match boost
    - Ordered bigram phrase overlap boost
    - Dense cosine similarity boost
    - Diversity penalty for excessive chunks from the same document (encourages multi-hop recall)
    """

    def __init__(self, diversity_penalty: float = 0.06) -> None:
        self.name = "heuristic_cross_feature"
        self.diversity_penalty = diversity_penalty

    def _bigrams(self, tokens: list[str]) -> set[tuple[str, str]]:
        return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        if not hits:
            return []

        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = self._bigrams(q_tokens)
        q_codes = {m.lower() for m in EXACT_CODE_RE.findall(query) if any(ch.isdigit() for ch in m)}
        q_lower = query.lower()

        max_rrf = max((h.rrf_score or h.score for h in hits), default=1.0) or 1.0
        max_bm25 = max((h.bm25_score for h in hits), default=1.0) or 1.0

        scored: list[tuple[float, RetrievalHit]] = []
        for hit in hits:
            c_text_lower = f"{hit.chunk.text} {' '.join(hit.chunk.tags)}".lower()
            c_tokens = tokenize(c_text_lower)
            c_set = set(c_tokens)
            c_bigrams = self._bigrams(c_tokens)

            rrf_norm = (hit.rrf_score or hit.score) / max_rrf
            bm25_norm = hit.bm25_score / max_bm25 if hit.bm25_score > 0 else 0.0
            dense_norm = max(0.0, min(1.0, hit.dense_score))
            coverage = len(q_set & c_set) / max(1, len(q_set))
            bigram_overlap = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0

            code_match = 0.0
            if q_codes:
                matched = sum(1 for code in q_codes if code in c_text_lower)
                code_match = matched / len(q_codes)

            heading_bonus = 0.0
            heading_tokens = set(tokenize(hit.chunk.heading))
            if q_set and heading_tokens:
                heading_bonus = len(q_set & heading_tokens) / max(1, len(q_set))

            # Slight boost if query asks about exact phrase present in text
            phrase_bonus = 0.08 if len(q_lower) > 8 and q_lower in c_text_lower else 0.0

            score = (
                0.26 * rrf_norm
                + 0.24 * coverage
                + 0.14 * dense_norm
                + 0.10 * bm25_norm
                + 0.12 * code_match
                + 0.08 * bigram_overlap
                + 0.06 * heading_bonus
                + phrase_bonus
            )
            scored.append((float(score), hit))

        scored.sort(key=lambda item: item[0], reverse=True)

        # Greedy MMR-lite document diversity selection (keeps top match per doc first, still allows 2nd)
        doc_counts: dict[str, int] = {}
        remaining = list(scored)
        selected: list[RetrievalHit] = []

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_adj = -1e9
            for idx, (base_score, hit) in enumerate(remaining):
                seen = doc_counts.get(hit.chunk.doc_id, 0)
                adj = base_score - self.diversity_penalty * seen
                if adj > best_adj:
                    best_adj = adj
                    best_idx = idx
            base_score, chosen = remaining.pop(best_idx)
            doc_counts[chosen.chunk.doc_id] = doc_counts.get(chosen.chunk.doc_id, 0) + 1
            selected.append(
                chosen.model_copy(
                    update={
                        "rerank_score": round(base_score, 4),
                        "score": round(base_score, 4),
                        "rank": len(selected) + 1,
                        "retriever": f"{chosen.retriever}+rerank",
                    }
                )
            )

        return selected


class HuggingFaceCrossEncoderReranker(Reranker):
    """Optional neural cross-encoder reranker via sentence-transformers / HuggingFace."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Run: pip install -e '.[embeddings]'"
            ) from exc
        self.name = f"hf_cross_encoder:{model_name}"
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        if not hits:
            return []
        pairs = [(query, h.chunk.text) for h in hits]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(scores, hits, strict=True), key=lambda x: float(x[0]), reverse=True)[
            :top_k
        ]
        results: list[RetrievalHit] = []
        for rank, (raw_score, hit) in enumerate(ranked, start=1):
            results.append(
                hit.model_copy(
                    update={
                        "rerank_score": float(raw_score),
                        "score": float(raw_score),
                        "rank": rank,
                        "retriever": f"{hit.retriever}+cross_encoder",
                    }
                )
            )
        return results


def build_reranker(settings: Settings) -> Reranker:
    """Instantiate configured reranker backend."""
    if settings.reranker_backend == "huggingface":
        return HuggingFaceCrossEncoderReranker(model_name=settings.huggingface_cross_encoder_model)
    return HeuristicCrossFeatureReranker()
