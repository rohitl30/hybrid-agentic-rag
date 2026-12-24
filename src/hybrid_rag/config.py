"""Configuration management via environment variables and .env files."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["local", "gemini", "openai", "anthropic", "huggingface"] = "local"
    embedding_backend: Literal[
        "tfidf_svd", "sentence_transformers", "openai", "gemini", "huggingface"
    ] = "tfidf_svd"
    reranker_backend: Literal["heuristic", "huggingface"] = "heuristic"

    # Optional provider settings (keys loaded only from environment)
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"
    gemini_embedding_model: str = "text-embedding-004"

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-5-sonnet-latest"

    huggingface_model: str = "Qwen/Qwen2.5-3B-Instruct"
    huggingface_embedding_model: str = "BAAI/bge-small-en-v1.5"
    huggingface_cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hf_token: str | None = None

    sentence_transformers_model: str = "all-MiniLM-L6-v2"

    # Paths & chunking
    corpus_dir: Path = Path("data/corpus")
    index_path: Path = Path("data/index/chunks_index.json")
    sqlite_index_path: Path = Path("data/index/chunks.db")
    eval_dataset_path: Path = Path("data/eval/golden_qa.jsonl")

    chunk_size: int = Field(default=180, ge=40, le=1000)
    chunk_overlap: int = Field(default=35, ge=0, le=300)
    default_top_k: int = Field(default=5, ge=1, le=25)
    rrf_k: int = Field(default=60, ge=1, le=200)
    svd_dimensions: int = Field(default=64, ge=8, le=512)
    min_evidence_score: float = Field(default=0.34, ge=0.0, le=1.0)
    max_rewrites: int = Field(default=2, ge=0, le=5)

    # API defaults
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
