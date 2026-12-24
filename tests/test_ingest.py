"""Tests for document ingestion, chunking, metadata extraction, and persistence."""

from __future__ import annotations

from pathlib import Path

from hybrid_rag.ingest import CorpusIndex, chunk_document, ingest_directory, parse_frontmatter

SAMPLE_MD = """---
doc_id: test-doc-01
title: Sample Payment Policy
domain: fintech
section: compliance
effective_date: 2025-01-01
version: 2.0
tags: [payments, iso-20022, err-4092]
---

# Sample Payment Policy

## Timeout Handling
Real-time payments use schema pacs.008 with a 20-second timeout. Error code ERR-4092 indicates a core ledger timeout at the receiving institution. Operators must issue a pacs.028 status request before initiating any retry.

## Reconciliation Controls
Daily three-way reconciliation compares gateway logs, central bank statements, and internal sub-ledger balances by 06:00 UTC. Escalate unresolved discrepancies past 120 seconds directly to the reconciliation desk with the original UETR identifier attached for tracing.
"""


def test_parse_frontmatter_extracts_metadata_and_tags() -> None:
    meta, body = parse_frontmatter(SAMPLE_MD)
    assert meta["doc_id"] == "test-doc-01"
    assert meta["domain"] == "fintech"
    assert meta["effective_date"] == "2025-01-01"
    assert meta["tags"] == ["payments", "iso-20022", "err-4092"]
    assert body.startswith("# Sample Payment Policy")


def test_chunk_document_respects_overlap_and_metadata() -> None:
    chunks = chunk_document(SAMPLE_MD, source_path="data/corpus/fintech/sample.md", chunk_size=30, chunk_overlap=8)
    assert len(chunks) >= 2
    assert all(c.doc_id == "test-doc-01" for c in chunks)
    assert all(c.domain == "fintech" for c in chunks)
    assert all(c.chunk_id.startswith("test-doc-01#c") for c in chunks)
    assert chunks[0].token_count > 0


def test_json_and_sqlite_roundtrip(tmp_path: Path) -> None:
    index = CorpusIndex(chunks=chunk_document(SAMPLE_MD, source_path="sample.md", chunk_size=80, chunk_overlap=10))
    json_path = index.save_json(tmp_path / "chunks.json")
    sqlite_path = index.save_sqlite(tmp_path / "chunks.db")

    loaded_json = CorpusIndex.load_json(json_path)
    loaded_sqlite = CorpusIndex.load_sqlite(sqlite_path)

    assert len(loaded_json) == len(index)
    assert len(loaded_sqlite) == len(index)
    assert [c.chunk_id for c in loaded_json.chunks] == [c.chunk_id for c in loaded_sqlite.chunks]
    assert loaded_sqlite.chunks[0].tags == ["payments", "iso-20022", "err-4092"]


def test_ingest_project_corpus_covers_four_domains() -> None:
    index = ingest_directory("data/corpus", chunk_size=180, chunk_overlap=35)
    assert len(index.doc_ids) == 24
    assert set(index.domains) == {"ecommerce", "ev_mobility", "fintech", "healthcare"}
    assert len(index) >= 48
