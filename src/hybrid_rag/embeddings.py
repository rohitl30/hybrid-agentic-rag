"""Plug-in embedding backends with zero-download local TF-IDF+SVD fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import Normalizer

if TYPE_CHECKING:
    from hybrid_rag.config import Settings


class EmbeddingBackend(ABC):
    """Abstract dense embedding backend interface."""

    name: str

    @abstractmethod
    def fit_documents(self, texts: list[str]) -> np.ndarray:
        """Embed corpus documents (fitting any local projection if applicable)."""

    @abstractmethod
    def embed_queries(self, queries: list[str]) -> np.ndarray:
        """Embed one or more search queries into L2-normalized dense vectors."""


class TfidfSvdEmbeddingBackend(EmbeddingBackend):
    """Deterministic local dense embeddings combining word/subword TF-IDF and TruncatedSVD.

    Runs 100% offline on CPU with zero downloads or API keys while capturing latent
    topical similarity and morphological overlap across paraphrased queries.
    """

    def __init__(self, n_components: int = 64, random_state: int = 42) -> None:
        self.name = "tfidf_svd"
        self.n_components = n_components
        self.random_state = random_state
        self._vectorizer: FeatureUnion | None = None
        self._svd: TruncatedSVD | None = None
        self._normalizer = Normalizer(norm="l2", copy=False)

    def _build_vectorizer(self) -> FeatureUnion:
        word_vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9._-]*\b",
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        )
        return FeatureUnion([("word", word_vec), ("char", char_vec)])

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        self._vectorizer = self._build_vectorizer()
        tfidf_matrix = self._vectorizer.fit_transform(texts)
        max_dim = min(self.n_components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        if max_dim >= 2:
            self._svd = TruncatedSVD(n_components=max_dim, random_state=self.random_state)
            dense = self._svd.fit_transform(tfidf_matrix)
        else:
            self._svd = None
            dense = tfidf_matrix.toarray()

        dense = self._normalizer.fit_transform(np.asarray(dense, dtype=np.float32))
        return dense

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("Embedding backend must be fit on documents before embedding queries.")
        tfidf_matrix = self._vectorizer.transform(queries)
        if self._svd is not None:
            dense = self._svd.transform(tfidf_matrix)
        else:
            dense = tfidf_matrix.toarray()
        return self._normalizer.transform(np.asarray(dense, dtype=np.float32))


class SentenceTransformersBackend(EmbeddingBackend):
    """Optional local neural embeddings via sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Run: pip install -e '.[embeddings]'"
            ) from exc
        self.name = f"sentence_transformers:{model_name}"
        self._model = SentenceTransformer(model_name)

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        vecs = self._model.encode(queries, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class OpenAIEmbeddingBackend(EmbeddingBackend):
    """Optional OpenAI embedding backend."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai is not installed. Run: pip install -e '.[openai]'") from exc
        self.name = f"openai:{model}"
        self._model = model
        self._client = OpenAI(api_key=api_key)

    def _embed(self, items: list[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=self._model, input=items)
        arr = np.asarray([d.embedding for d in resp.data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self._embed(queries)


class GeminiEmbeddingBackend(EmbeddingBackend):
    """Optional Google Gemini embedding backend."""

    def __init__(self, api_key: str, model: str = "text-embedding-004") -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError("google-genai is not installed. Run: pip install -e '.[gemini]'") from exc
        self.name = f"gemini:{model}"
        self._model = model
        self._client = genai.Client(api_key=api_key)

    def _embed(self, items: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for text in items:
            resp = self._client.models.embed_content(model=self._model, contents=text)
            vectors.append(list(resp.embeddings[0].values))
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self._embed(queries)


class HuggingFaceEmbeddingBackend(EmbeddingBackend):
    """Optional HuggingFace feature-extraction embedding backend."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers/torch not installed. Run: pip install -e '.[huggingface]'"
            ) from exc
        self.name = f"huggingface:{model_name}"
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        self._model.eval()

    def _embed(self, items: list[str]) -> np.ndarray:
        with self._torch.no_grad():
            enc = self._tokenizer(
                items, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            out = self._model(**enc).last_hidden_state[:, 0]
            out = self._torch.nn.functional.normalize(out, p=2, dim=1)
        return out.cpu().numpy().astype(np.float32)

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self._embed(queries)


def build_embedding_backend(settings: Settings) -> EmbeddingBackend:
    """Instantiate configured embedding backend from Settings."""
    backend = settings.embedding_backend
    if backend == "tfidf_svd":
        return TfidfSvdEmbeddingBackend(n_components=settings.svd_dimensions)
    if backend == "sentence_transformers":
        return SentenceTransformersBackend(model_name=settings.sentence_transformers_model)
    if backend == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for EMBEDDING_BACKEND=openai")
        return OpenAIEmbeddingBackend(
            api_key=settings.openai_api_key, model=settings.openai_embedding_model
        )
    if backend == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for EMBEDDING_BACKEND=gemini")
        return GeminiEmbeddingBackend(
            api_key=settings.gemini_api_key, model=settings.gemini_embedding_model
        )
    if backend == "huggingface":
        return HuggingFaceEmbeddingBackend(model_name=settings.huggingface_embedding_model)
    raise ValueError(f"Unsupported embedding backend: {backend}")
