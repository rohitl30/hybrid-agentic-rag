"""Multi-provider LLM generation adapters with deterministic offline local fallback."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from hybrid_rag.retrievers import tokenize
from hybrid_rag.schemas import RetrievalHit

if TYPE_CHECKING:
    from hybrid_rag.config import Settings

SYSTEM_PROMPT = (
    "You are a grounded enterprise RAG assistant. Answer the user's question ONLY using "
    "the supplied evidence chunks. Every factual sentence must include an inline citation "
    "using the exact bracket format [chunk_id] (for example, [fin-iso20022-01#c02]). "
    "If the evidence does not contain the answer, respond strictly with: "
    "\"I don't have sufficient grounded evidence in the knowledge base to answer this question.\""
)

ABSTENTION_TEXT = (
    "I don't have sufficient grounded evidence in the knowledge base to answer this question."
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def format_evidence_context(hits: list[RetrievalHit]) -> str:
    """Format retrieved chunks as clearly delimited citation-tagged blocks."""
    blocks = []
    for hit in hits:
        c = hit.chunk
        blocks.append(
            f"[{c.chunk_id}] (domain={c.domain}, title={c.title}, effective={c.effective_date})\n{c.text}"
        )
    return "\n\n".join(blocks)


class LLMProvider(ABC):
    """Abstract text generation provider."""

    name: str

    @abstractmethod
    def generate(self, query: str, hits: list[RetrievalHit], max_sentences: int = 4) -> str:
        """Produce a grounded answer with inline [doc_id#chunk] citations."""


class LocalExtractiveProvider(LLMProvider):
    """Deterministic zero-key extractive synthesizer with strict inline citations.

    Selects the highest-scoring evidence sentences across top retrieved chunks (favoring
    document diversity for comparative/multi-hop questions) and cites every bullet directly.
    """

    def __init__(self) -> None:
        self.name = "local_extractive"

    def generate(self, query: str, hits: list[RetrievalHit], max_sentences: int = 5) -> str:
        if not hits:
            return ABSTENTION_TEXT

        q_tokens = set(tokenize(query))
        candidate_sentences: list[tuple[float, str, str, str]] = []

        for rank_idx, hit in enumerate(hits):
            cid = hit.chunk.chunk_id
            doc_id = hit.chunk.doc_id
            # Strip repeated title prefix added during ingestion for cleaner answers
            text = hit.chunk.text
            if ": " in text and len(text.split(": ", 1)[0]) < 120:
                text = text.split(": ", 1)[1]
            # Split into clean sentences/bullets
            lines = [ln.strip().lstrip("-*• ").strip() for ln in text.splitlines() if ln.strip()]
            segments: list[str] = []
            for ln in lines:
                segments.extend(s.strip() for s in SENTENCE_SPLIT_RE.split(ln) if s.strip())

            for seg in segments:
                if len(seg.split()) < 4:
                    continue
                s_tokens = set(tokenize(seg))
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
                # Reward rank, query overlap, and concrete numeric/code density
                specificity = 0.06 if re.search(r"\d", seg) else 0.0
                score = 0.65 * overlap + 0.25 * (1.0 / (1.0 + 0.35 * rank_idx)) + specificity
                candidate_sentences.append((score, doc_id, cid, seg.rstrip(".")))

        if not candidate_sentences:
            return ABSTENTION_TEXT

        candidate_sentences.sort(key=lambda item: item[0], reverse=True)

        # Pick diverse evidence sentences across distinct docs first, then fill by score
        chosen: list[tuple[str, str]] = []
        used_texts: set[str] = set()
        used_docs: set[str] = set()

        for _, doc_id, cid, sent in candidate_sentences:
            norm = sent.lower()
            if norm in used_texts:
                continue
            if doc_id not in used_docs:
                chosen.append((cid, sent))
                used_texts.add(norm)
                used_docs.add(doc_id)
            if len(chosen) >= min(2, max_sentences):
                break

        for _, _, cid, sent in candidate_sentences:
            if len(chosen) >= max_sentences:
                break
            norm = sent.lower()
            if norm in used_texts:
                continue
            chosen.append((cid, sent))
            used_texts.add(norm)

        bullets = [f"- {sent}. [{cid}]" for cid, sent in chosen]
        return "\n".join(bullets)


class OpenAIProvider(LLMProvider):
    """Optional OpenAI Chat Completions provider."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai is not installed. Run: pip install -e '.[openai]'") from exc
        self.name = f"openai:{model}"
        self._model = model
        self._client = OpenAI(api_key=api_key)

    def generate(self, query: str, hits: list[RetrievalHit], max_sentences: int = 5) -> str:
        context = format_evidence_context(hits)
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {query}\n\nEvidence:\n{context}"},
            ],
        )
        return (resp.choices[0].message.content or ABSTENTION_TEXT).strip()


class GeminiProvider(LLMProvider):
    """Optional Google Gemini provider."""

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError("google-genai is not installed. Run: pip install -e '.[gemini]'") from exc
        self.name = f"gemini:{model}"
        self._model = model
        self._client = genai.Client(api_key=api_key)

    def generate(self, query: str, hits: list[RetrievalHit], max_sentences: int = 5) -> str:
        context = format_evidence_context(hits)
        prompt = f"{SYSTEM_PROMPT}\n\nQuestion: {query}\n\nEvidence:\n{context}"
        resp = self._client.models.generate_content(model=self._model, contents=prompt)
        return (resp.text or ABSTENTION_TEXT).strip()


class AnthropicProvider(LLMProvider):
    """Optional Anthropic Claude provider."""

    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-latest") -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic is not installed. Run: pip install -e '.[anthropic]'"
            ) from exc
        self.name = f"anthropic:{model}"
        self._model = model
        self._client = Anthropic(api_key=api_key)

    def generate(self, query: str, hits: list[RetrievalHit], max_sentences: int = 5) -> str:
        context = format_evidence_context(hits)
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=512,
            temperature=0.0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Question: {query}\n\nEvidence:\n{context}"}],
        )
        text = "".join(block.text for block in resp.content if hasattr(block, "text"))
        return (text or ABSTENTION_TEXT).strip()


class HuggingFaceProvider(LLMProvider):
    """Optional local HuggingFace transformers text-generation provider."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct") -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers/torch not installed. Run: pip install -e '.[huggingface]'"
            ) from exc
        self.name = f"huggingface:{model_name}"
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

    def generate(self, query: str, hits: list[RetrievalHit], max_sentences: int = 5) -> str:
        context = format_evidence_context(hits)
        prompt = f"{SYSTEM_PROMPT}\n\nQuestion: {query}\n\nEvidence:\n{context}\n\nAnswer:"
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with self._torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=256, do_sample=False)
        decoded = self._tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return decoded.strip() or ABSTENTION_TEXT


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider from Settings."""
    provider = settings.llm_provider
    if provider == "local":
        return LocalExtractiveProvider()
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
        return OpenAIProvider(api_key=settings.openai_api_key, model=settings.openai_model)
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for LLM_PROVIDER=gemini")
        return GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for LLM_PROVIDER=anthropic")
        return AnthropicProvider(
            api_key=settings.anthropic_api_key, model=settings.anthropic_model
        )
    if provider == "huggingface":
        return HuggingFaceProvider(model_name=settings.huggingface_model)
    raise ValueError(f"Unsupported LLM provider: {provider}")
