"""Interactive Streamlit demo for Hybrid Agentic RAG."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from hybrid_rag.config import get_settings
from hybrid_rag.graph import HybridAgenticRAG
from hybrid_rag.ingest import build_or_load_index
from hybrid_rag.schemas import PipelineMode

st.set_page_config(
    page_title="Hybrid Agentic RAG Explorer",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource(show_spinner="Indexing multi-domain corpus...")
def load_engine() -> HybridAgenticRAG:
    settings = get_settings()
    index = build_or_load_index(
        corpus_dir=settings.corpus_dir,
        json_path=settings.index_path,
        sqlite_path=settings.sqlite_index_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return HybridAgenticRAG(index=index, settings=settings)


SAMPLE_QUERIES = [
    "What should operations do after a FedNow payment fails with ERR-4092?",
    "Compare the ISO 20022 instant payment timeout handling in fintech with the checkout payment gateway timeout fallback in e-commerce.",
    "How do hospitals keep clinicians from ignoring serious prescription warnings caused by constant pop-up noise?",
    "What is the recall remediation procedure for coolant pump SKU-EV-8840?",
    "What is the corporate income tax rate for commercial colonies operating on Mars?",
]

engine = load_engine()

st.title("Hybrid Agentic RAG Explorer")
st.caption(
    f"LangGraph Orchestration • BM25 + Dense RRF ({engine.embedding_backend.name}) • "
    f"Reranker ({engine.reranker.name}) • Generator ({engine.llm_provider.name})"
)

with st.sidebar:
    st.header("Configuration")
    mode: PipelineMode = st.selectbox(
        "Primary Pipeline Mode",
        options=["agentic_hybrid_rerank", "hybrid_rrf", "dense_only", "bm25_only"],
        index=0,
    )
    top_k = st.slider("Top-K Chunks", min_value=2, max_value=10, value=5)
    compare_modes = st.checkbox("Compare all 4 modes side-by-side", value=False)
    st.divider()
    st.markdown(f"**Indexed Docs:** {len(engine.index.doc_ids)}")
    st.markdown(f"**Indexed Chunks:** {len(engine.index)}")
    st.markdown(f"**Domains:** {', '.join(engine.index.domains)}")

selected_sample = st.selectbox("Try a curated example query:", ["(Custom)"] + SAMPLE_QUERIES)
default_q = "" if selected_sample == "(Custom)" else selected_sample
query = st.text_input(
    "Ask a question across Fintech, Healthcare, E-Commerce, or EV/Mobility:",
    value=default_q,
    placeholder="e.g., How do CMS-0057-F APIs connect to prior authorization turnaround SLAs?",
)

if st.button("Run Pipeline", type="primary") and query.strip():
    if compare_modes:
        st.subheader("Side-by-Side Retrieval Mode Comparison")
        cols = st.columns(4)
        for col, m in zip(cols, ["bm25_only", "dense_only", "hybrid_rrf", "agentic_hybrid_rerank"]):
            resp = engine.run(query.strip(), mode=m, top_k=top_k)  # type: ignore[arg-type]
            with col:
                st.markdown(f"### `{m}`")
                st.metric("Latency", f"{resp.latency_ms:.1f} ms")
                st.metric("Grounding", f"{resp.verification.grounding_rate:.0%}")
                st.metric("Confidence", f"{resp.confidence:.3f}")
                if resp.abstained:
                    st.warning("Abstained (insufficient evidence)")
                else:
                    st.markdown(resp.answer)
                st.caption("Top Docs: " + ", ".join(dict.fromkeys(h.chunk.doc_id for h in resp.sources)))
    else:
        resp = engine.run(query.strip(), mode=mode, top_k=top_k)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Query Type", resp.query_type)
        c2.metric("Confidence", f"{resp.confidence:.3f}")
        c3.metric("Grounding", f"{resp.verification.grounding_rate:.0%}")
        c4.metric("Retries", str(resp.retries))
        c5.metric("Latency", f"{resp.latency_ms:.1f} ms")

        st.subheader("Answer")
        if resp.abstained:
            st.warning(resp.answer)
        else:
            st.success(resp.answer)

        left, right = st.columns([1.2, 1])
        with left:
            st.subheader("Retrieved & Cited Evidence")
            for hit in resp.sources:
                with st.expander(
                    f"#{hit.rank} [{hit.chunk.chunk_id}] — {hit.chunk.title} (score={hit.score:.4f})"
                ):
                    st.markdown(
                        f"**Domain:** `{hit.chunk.domain}` | **Section:** `{hit.chunk.section}` | "
                        f"**Effective:** `{hit.chunk.effective_date}` | **Retriever:** `{hit.retriever}`"
                    )
                    st.write(hit.chunk.text)

        with right:
            st.subheader("LangGraph Execution Trace")
            trace_df = pd.DataFrame(
                [
                    {
                        "Node": step.node,
                        "Latency (ms)": step.latency_ms,
                        "Summary": step.summary,
                    }
                    for step in resp.trace
                ]
            )
            st.dataframe(trace_df, use_container_width=True, hide_index=True)
            st.markdown(
                f"**Valid citations:** `{resp.verification.valid_citations}`  \n"
                f"**Invalid citations:** `{resp.verification.invalid_citations}`"
            )
