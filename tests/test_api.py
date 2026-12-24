"""Tests for FastAPI endpoints using TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from hybrid_rag.api import create_app
from hybrid_rag.config import Settings
from hybrid_rag.ingest import ingest_directory


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        llm_provider="local",
        corpus_dir=Path("data/corpus"),
        index_path=tmp_path / "chunks.json",
        sqlite_index_path=tmp_path / "chunks.db",
    )
    index = ingest_directory("data/corpus")
    app = create_app(settings=settings, index=index)
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["documents_indexed"] == 24
    assert body["provider"] == "local_extractive"


def test_query_endpoint_grounded_and_abstention(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r1 = client.post(
        "/query",
        json={"query": "What is the recall remediation for SKU-EV-8840?", "mode": "agentic_hybrid_rerank"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["abstained"] is False
    assert d1["citations"]
    assert d1["verification"]["is_grounded"] is True
    assert d1["trace"]

    r2 = client.post(
        "/query",
        json={"query": "What is the baggage allowance for Lufthansa business class?"},
    )
    assert r2.status_code == 200
    assert r2.json()["abstained"] is True


def test_ingest_and_metrics_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    client.post("/query", json={"query": "What is CPT-99454?", "mode": "hybrid_rrf"})

    ingest_resp = client.post("/ingest", json={"force_rebuild": True})
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["status"] == "reindexed"

    bad_ingest = client.post("/ingest", json={"corpus_dir": "does/not/exist"})
    assert bad_ingest.status_code == 404

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["total_queries"] == 1
    assert "hybrid_rrf" in m["queries_by_mode"]
