"""Citation extraction and claim-level grounding verification."""

from __future__ import annotations

import re

from hybrid_rag.retrievers import tokenize
from hybrid_rag.schemas import CitationVerification, RetrievalHit

CITATION_RE = re.compile(r"\[([a-zA-Z0-9._-]+#[a-zA-Z0-9._-]+)\]")
# Split sentences WITHOUT detaching trailing inline citations like ". [doc-id#c01]"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def extract_citations(answer: str) -> list[str]:
    """Extract unique inline [doc_id#chunk_id] citation keys from an answer."""
    seen: list[str] = []
    for match in CITATION_RE.findall(answer):
        if match not in seen:
            seen.append(match)
    return seen


def verify_citations(
    answer: str,
    hits: list[RetrievalHit],
    abstained: bool = False,
    min_overlap: float = 0.25,
) -> CitationVerification:
    """Verify that factual claims cite real retrieved chunks and align lexically with them."""
    if abstained:
        return CitationVerification(
            is_grounded=True,
            grounding_rate=1.0,
            cited_chunk_ids=[],
            valid_citations=[],
            invalid_citations=[],
            unsupported_claims=[],
            total_claims=0,
            supported_claims=0,
        )

    chunk_lookup = {hit.chunk.chunk_id: hit.chunk for hit in hits}
    cited = extract_citations(answer)
    valid = [c for c in cited if c in chunk_lookup]
    invalid = [c for c in cited if c not in chunk_lookup]

    # Split non-empty factual lines/sentences
    raw_segments: list[str] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line:
            continue
        if line.lower().startswith(("summary:", "sources:", "note:")):
            continue
        raw_segments.extend(s.strip() for s in SENTENCE_RE.split(line) if s.strip())

    # Filter out very short boilerplate lines
    claims = [seg for seg in raw_segments if len(seg.split()) >= 5]
    if not claims:
        is_ok = bool(valid) and not invalid
        return CitationVerification(
            is_grounded=is_ok,
            grounding_rate=1.0 if is_ok else 0.0,
            cited_chunk_ids=cited,
            valid_citations=valid,
            invalid_citations=invalid,
            unsupported_claims=[],
            total_claims=0,
            supported_claims=0,
        )

    supported = 0
    unsupported: list[str] = []
    for claim in claims:
        claim_cites = [c for c in CITATION_RE.findall(claim) if c in chunk_lookup]
        if not claim_cites:
            unsupported.append(claim[:120])
            continue
        claim_clean = CITATION_RE.sub("", claim)
        c_tokens = set(tokenize(claim_clean))
        if not c_tokens:
            supported += 1
            continue

        evidence_text = " ".join(chunk_lookup[cid].text for cid in claim_cites)
        e_tokens = set(tokenize(evidence_text))
        overlap = len(c_tokens & e_tokens) / max(1, len(c_tokens))
        if overlap >= min_overlap:
            supported += 1
        else:
            unsupported.append(claim[:120])

    rate = supported / max(1, len(claims))
    is_grounded = (not invalid) and rate >= 0.75
    return CitationVerification(
        is_grounded=is_grounded,
        grounding_rate=round(rate, 4),
        cited_chunk_ids=cited,
        valid_citations=valid,
        invalid_citations=invalid,
        unsupported_claims=unsupported,
        total_claims=len(claims),
        supported_claims=supported,
    )
