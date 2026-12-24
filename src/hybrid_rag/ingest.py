"""Document ingestion, recursive chunking, metadata extraction, and JSON/SQLite indexing."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_rag.schemas import DocumentChunk

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`-])")


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse lightweight YAML-style frontmatter without requiring PyYAML."""
    match = FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text.strip()

    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            items = [item.strip().strip("'\"") for item in val[1:-1].split(",") if item.strip()]
            meta[key] = items
        else:
            meta[key] = val.strip("'\"")

    body = raw_text[match.end() :].strip()
    return meta, body


def _count_tokens(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _split_into_sections(body: str) -> list[tuple[str, str]]:
    """Split markdown body by H1-H3 headings while keeping heading context."""
    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    buffer: list[str] = []

    for line in body.splitlines():
        heading_match = HEADING_RE.match(line.strip())
        if heading_match:
            if buffer:
                content = "\n".join(buffer).strip()
                if content:
                    sections.append((current_heading, [content]))
                buffer = []
            current_heading = heading_match.group(2).strip()
        else:
            buffer.append(line)

    if buffer:
        content = "\n".join(buffer).strip()
        if content:
            sections.append((current_heading, [content]))

    if not sections:
        return [("", body.strip())]
    return [(heading, "\n".join(parts).strip()) for heading, parts in sections if parts]


def _recursive_chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Chunk text recursively by paragraph, then sentence, then word window with overlap."""
    text = text.strip()
    if not text:
        return []
    if _count_tokens(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if _count_tokens(para) <= chunk_size:
            units.append(para)
        else:
            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sentences:
                if _count_tokens(sent) <= chunk_size:
                    units.append(sent)
                else:
                    words = sent.split()
                    step = max(1, chunk_size - chunk_overlap)
                    for i in range(0, len(words), step):
                        units.append(" ".join(words[i : i + chunk_size]))

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = _count_tokens(unit)
        if current and current_tokens + unit_tokens > chunk_size:
            chunks.append("\n\n".join(current))
            # Build overlap tail using trailing words
            overlap_words: list[str] = []
            if chunk_overlap > 0:
                tail_words = " ".join(current).split()
                overlap_words = tail_words[-chunk_overlap:]
            current = [" ".join(overlap_words)] if overlap_words else []
            current_tokens = len(overlap_words)

        current.append(unit)
        current_tokens += unit_tokens

    if current:
        final_chunk = "\n\n".join(current).strip()
        if final_chunk:
            chunks.append(final_chunk)

    return chunks


def chunk_document(
    raw_text: str,
    source_path: str | Path,
    chunk_size: int = 180,
    chunk_overlap: int = 35,
) -> list[DocumentChunk]:
    """Extract metadata and recursively split a markdown document into DocumentChunk items."""
    path = Path(source_path)
    meta, body = parse_frontmatter(raw_text)

    doc_id = str(meta.get("doc_id") or path.stem)
    title = str(meta.get("title") or path.stem.replace("_", " ").title())
    domain = str(meta.get("domain") or path.parent.name or "general")
    section_meta = str(meta.get("section") or "general")
    effective_date = str(meta.get("effective_date") or "unknown")
    version = str(meta.get("version") or "1.0")
    tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []

    sections = _split_into_sections(body)
    chunks: list[DocumentChunk] = []
    counter = 0

    for heading, content in sections:
        # Merge title/heading context directly into chunk text for strong retrieval grounding
        sub_chunks = _recursive_chunk_text(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for sub in sub_chunks:
            counter += 1
            header_prefix = f"{title} — {heading}: " if heading and heading != title else f"{title}: "
            full_text = f"{header_prefix}{sub}" if not sub.startswith(title) else sub
            chunk_id = f"{doc_id}#c{counter:02d}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    title=title,
                    domain=domain,
                    section=section_meta,
                    effective_date=effective_date,
                    version=version,
                    tags=[str(t) for t in tags],
                    heading=heading or title,
                    text=full_text.strip(),
                    source_path=str(path).replace("\\", "/"),
                    token_count=_count_tokens(full_text),
                )
            )

    return chunks


@dataclass
class CorpusIndex:
    """In-memory corpus collection with JSON and SQLite persistence helpers."""

    chunks: list[DocumentChunk]

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self.chunks})

    @property
    def domains(self) -> list[str]:
        return sorted({c.domain for c in self.chunks})

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = [c.model_dump() for c in self.chunks]
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> CorpusIndex:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(chunks=[DocumentChunk.model_validate(item) for item in raw])

    def save_sqlite(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(out) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    section TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    version TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    heading TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    token_count INTEGER NOT NULL
                )
                """
            )
            conn.execute("DELETE FROM chunks")
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, title, domain, section, effective_date,
                    version, tags_json, heading, text, source_path, token_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.title,
                        c.domain,
                        c.section,
                        c.effective_date,
                        c.version,
                        json.dumps(c.tags),
                        c.heading,
                        c.text,
                        c.source_path,
                        c.token_count,
                    )
                    for c in self.chunks
                ],
            )
            conn.commit()
        return out

    @classmethod
    def load_sqlite(cls, path: str | Path) -> CorpusIndex:
        with sqlite3.connect(Path(path)) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, doc_id, title, domain, section, effective_date,
                       version, tags_json, heading, text, source_path, token_count
                FROM chunks ORDER BY chunk_id
                """
            ).fetchall()
        chunks = [
            DocumentChunk(
                chunk_id=r[0],
                doc_id=r[1],
                title=r[2],
                domain=r[3],
                section=r[4],
                effective_date=r[5],
                version=r[6],
                tags=json.loads(r[7]),
                heading=r[8],
                text=r[9],
                source_path=r[10],
                token_count=r[11],
            )
            for r in rows
        ]
        return cls(chunks=chunks)


def ingest_directory(
    corpus_dir: str | Path,
    chunk_size: int = 180,
    chunk_overlap: int = 35,
) -> CorpusIndex:
    """Recursively ingest all markdown and text files in corpus_dir."""
    root = Path(corpus_dir)
    if not root.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {root}")

    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt"}
    )
    all_chunks: list[DocumentChunk] = []
    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        all_chunks.extend(
            chunk_document(
                raw_text=text,
                source_path=file_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return CorpusIndex(chunks=all_chunks)


def build_or_load_index(
    corpus_dir: str | Path,
    json_path: str | Path | None = None,
    sqlite_path: str | Path | None = None,
    chunk_size: int = 180,
    chunk_overlap: int = 35,
    force_rebuild: bool = False,
) -> CorpusIndex:
    """Load persisted index if present, otherwise ingest and persist to JSON and SQLite."""
    if not force_rebuild and json_path and Path(json_path).exists():
        return CorpusIndex.load_json(json_path)
    if not force_rebuild and sqlite_path and Path(sqlite_path).exists():
        return CorpusIndex.load_sqlite(sqlite_path)

    index = ingest_directory(corpus_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if json_path:
        index.save_json(json_path)
    if sqlite_path:
        index.save_sqlite(sqlite_path)
    return index
