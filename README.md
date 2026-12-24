# Hybrid Agentic RAG

A production-oriented **Agentic Retrieval-Augmented Generation (RAG)** system orchestrated with **LangGraph** and **LangChain Core**, combining lexical **BM25** and **dense vector** retrieval via **Reciprocal Rank Fusion (RRF)**, cross-feature reranking, claim-level citation verification, adaptive query rewriting, automated evaluation, FastAPI serving, and a Streamlit explorer.

Runs **100% offline out-of-the-box** with zero API keys or model downloads (deterministic local TF-IDF+SVD dense embeddings + citation-grounded extractive synthesis), while providing clean plug-in adapters for **OpenAI**, **Google Gemini**, **Anthropic Claude**, **Hugging Face**, and **Sentence-Transformers**.

---

## Architecture

```mermaid
flowchart LR
    U["User Query"] --> R["classify_and_route\n(exact_code | factual | multi_hop | out_of_scope)"]
    R --> H["retrieve_hybrid\nBM25 + Dense Vector + Weighted RRF"]
    H --> K["rerank\nCross-Feature + Doc Diversity\n(optional HF Cross-Encoder)"]
    K --> G["generate\nGrounded Answer with [doc_id#chunk]\nor Abstention"]
    G --> V["grade_and_verify\nCitation Validity & Claim Overlap"]
    V -- "grounded or max retries" --> O["Structured RAGResponse\nAnswer + Citations + Trace"]
    V -- "ungrounded / weak evidence\n& retry < max_rewrites" --> W["rewrite_query\nAcronym Expansion / Token Distillation"]
    W --> H
```

### Core Components
- **Orchestration (`src/hybrid_rag/graph.py`)**: Stateful LangGraph workflow implementing query routing, multi-hop sub-query decomposition, hybrid RRF fusion, reranking, abstention gating, citation verification, and conditional query-rewrite retries (max 2).
- **Hybrid Retrieval (`src/hybrid_rag/retrievers.py`, `embeddings.py`)**: Code-preserving tokenizer (`ERR-4092`, `CPT-99214`, `SKU-EV-8840`, `pacs.028`, `10.4`) paired with `BM25Okapi` and plug-in dense embeddings (default: local word+subword `TfidfVectorizer` + `TruncatedSVD`, L2-normalized).
- **Reranking (`src/hybrid_rag/reranker.py`)**: Cross-feature reranker blending RRF score, query coverage, exact identifier match, ordered bigram overlap, heading match, dense similarity, and MMR-lite document diversity (plus optional Hugging Face Cross-Encoder).
- **Verification & Safety (`src/hybrid_rag/verifier.py`)**: Verifies every factual sentence attaches a valid retrieved `[doc_id#chunk]` citation and meets lexical evidence-overlap thresholds; abstains cleanly below `MIN_EVIDENCE_SCORE=0.34` or on out-of-scope routing.
- **Ingestion (`src/hybrid_rag/ingest.py`)**: YAML-frontmatter parser, heading-aware recursive chunker with overlap, and dual JSON + SQLite persistent indexing.
- **Multi-Provider Adapters (`src/hybrid_rag/providers.py`)**: Cleanly switches among `local`, `gemini`, `openai`, `anthropic`, and `huggingface` via `.env`.
- **Serving & UI**: FastAPI service (`src/hybrid_rag/api.py`) + Streamlit explorer (`app/streamlit_app.py`) + Docker / Compose + GitHub Actions CI.

---

## Multi-Domain Corpus & Golden Evaluation Set

- **Corpus (`data/corpus/`)**: 24 curated Markdown policy & engineering docs (**67 chunks**) across 4 domains:
  - **Fintech** (6 docs): ISO 20022/FedNow `ERR-4092`, PCI DSS v4.0.1 tokenization, Visa CE 3.0 chargebacks, AML/SAR monitoring, Same Day ACH/Nacha return codes, KYC/CDD/BOI.
  - **Healthcare** (6 docs): HL7 FHIR R4 / `CMS-0057-F`, HIPAA Safe Harbor & Expert Determination, E/M coding (`CPT-99214`/`99215`), prior auth SLAs & `PR-AUTH-302`, RPM (`CPT-99454`), CDS alert fatigue & `ERR-RX-218`.
  - **E-Commerce** (6 docs): OMS/ATP split shipments, returns abuse (`REF-904`), dynamic pricing & MAP floors, economic nexus sales tax, hybrid product search/LTR, checkout idempotency & P99 SLOs.
  - **EV & Mobility** (6 docs): OCPP 2.0.1 / ISO 15118 & `CHG-ERR-714`, NMC vs LFP thermal derating, depot dynamic load balancing & V2G, battery warranty & recall `SKU-EV-8840`, EPA vs WLTP range telemetry, NEVI 97% uptime formula.
- **Golden Eval (`data/eval/golden_qa.jsonl`)**: 36 curated queries — `8 exact_code`, `8 semantic_paraphrase`, `8 factual`, `6 multi_hop`, and `6 out_of_scope` (unanswerable).

---

## What We Measured (KPIs & Goals)

The goal of this project is to build an **evaluatable, citation-grounded hybrid agentic RAG pipeline** that outperforms single-strategy retrieval on mixed enterprise queries (exact error codes, paraphrased questions, multi-hop comparisons, and unanswerable prompts) while keeping latency predictable.

| KPI | What It Measures | Why It Matters |
|---|---|---|
| **Recall@5** | Fraction of expected source documents found in the top 5 | Ceiling on whether the generator even sees the right evidence |
| **MRR / NDCG@5** | How high the most relevant chunks rank inside the top 5 | Better ordering improves answer quality and cuts context noise |
| **Citation Grounding** | Fraction of factual sentences backed by a valid `[doc_id#chunk]` | Core trust metric for enterprise RAG — catches unsupported claims |
| **Keyword Coverage** | Share of expected answer facts/terms present in the response | Measures completeness on single-hop and multi-hop queries |
| **Abstention Accuracy** | Correctly answering answerable queries *and* declining out-of-scope ones | Prevents hallucinated answers when the corpus lacks evidence |
| **P50 / P95 Latency (ms)** | Median and tail end-to-end query latency | Captures the real serving cost of hybrid search, reranking, and retries |

---

## Measured Benchmark Results (Local CPU, Python 3.12)

All metrics below were **actually executed** via `python scripts/run_benchmark.py` using `tfidf_svd` embeddings, `heuristic_cross_feature` reranker, `local_extractive` generator, `top_k=5`, and `min_evidence_score=0.34`. Raw machine-readable outputs are stored in [benchmark_results.json](results/benchmark_results.json) and [benchmark_summary.csv](results/benchmark_summary.csv).

| Pipeline Mode | Recall@5 | MRR | NDCG@5 | Citation Grounding | Keyword Coverage | Abstention Accuracy | Avg Retries | P50 Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | 1.0000 | 0.9417 | 0.9564 | 1.0000 | 0.5417 | 0.8611 | 0.00 | 3.46 | 4.82 |
| `dense_only` | 1.0000 | 0.9667 | 0.9754 | 1.0000 | 0.5550 | 0.8889 | 0.00 | 18.72 | 20.65 |
| `hybrid_rrf` | 1.0000 | 0.9583 | 0.9687 | 1.0000 | 0.5817 | 0.9444 | 0.00 | 18.23 | 20.68 |
| `agentic_hybrid_rerank` | 1.0000 | 0.9611 | 0.9710 | 1.0000 | 0.5867 | 0.8611 | 0.25 | 28.85 | 77.10 |

### Where Each Stage Improved Results
- **Highest Overall Answer Coverage (`agentic_hybrid_rerank`)**: Achieved **0.5867** overall Keyword Coverage (**+4.5 pp vs. `bm25_only`**, **+3.2 pp vs. `dense_only`**), leading both **`multi_hop` (`0.6667` vs. `0.5667` BM25 / `0.6333` dense)** and **`exact_code` (`0.6875` vs. `0.6625` across all three baselines)**.
- **Best Abstention Calibration (`hybrid_rrf`)**: Improved overall Abstention Accuracy from **0.8611 (`bm25_only`) → 0.9444 (+8.3 pp)** by balancing lexical and semantic confidence scores at `min_evidence_score=0.34`.
- **Stronger Semantic Ranking (`dense_only` & `hybrid_rrf`)**: On `semantic_paraphrase` queries lacking exact keyword overlap, dense retrieval boosted MRR from **0.7812 (`bm25_only`) → 0.8750 (+9.4 pp)**, while the full agentic pipeline reached **0.8542 (+7.3 pp)**.
- **Grounded Generation (`1.0000`)**: Fixing a sentence-splitting regex bug caught during evaluation restored **100% inline citation grounding** and cut unnecessary retry loops dramatically (from `1.78` → `0.25` avg retries/query).
- **Sub-30 ms Local P50 Latency**: Even with query routing, hybrid RRF, reranking, and verification, median local CPU latency is **28.85 ms** (`hybrid_rrf`: **18.23 ms**).

### Charts

![Retrieval Quality Comparison](docs/assets/retrieval_comparison.png)

![End-to-End Generation Quality and Safety Metrics](docs/assets/end_to_end_metrics.png)

![Quality vs Latency Tradeoff](docs/assets/latency_tradeoff.png)

---

## Quickstart (Local Python 3.12, Zero Keys Needed)

```powershell
# 1. Create and activate Python 3.12 virtualenv
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install package + dev & UI dependencies
pip install -e ".[dev,ui]"

# 3. Copy environment template (defaults to offline local mode)
Copy-Item .env.example .env

# 4. Ingest corpus into JSON + SQLite indexes
hybrid-rag ingest --force

# 5. Run a query from the CLI
hybrid-rag query "What should operations do after a FedNow payment fails with ERR-4092?" --mode agentic_hybrid_rerank

# 6. Run tests, lint, and full benchmark + chart generation
ruff check src tests scripts
pytest -v
python scripts/run_benchmark.py --output-dir results --charts-dir docs/assets
```

### Optional Provider / Model Extras
Heavy ML and cloud SDKs are isolated behind optional extras so the default Windows CPU install stays fast:
```powershell
pip install -e ".[embeddings]"   # sentence-transformers (local dense + cross-encoder)
pip install -e ".[openai]"       # OpenAI GPT + text-embedding-3
pip install -e ".[gemini]"       # Google Gemini + text-embedding-004
pip install -e ".[anthropic]"    # Anthropic Claude
pip install -e ".[huggingface]"  # HuggingFace Transformers + bitsandbytes quantization
```

---

## Serving: FastAPI & Streamlit

### FastAPI
```powershell
uvicorn hybrid_rag.api:app --host 0.0.0.0 --port 8000
```
Endpoints:
- `GET /health` — index size, domains, active provider/embedding/reranker backends
- `POST /query` — structured `RAGResponse` with answer, inline citations, retrieved chunks, verification report, retries, latency, and LangGraph trace
- `POST /ingest` — rebuild JSON & SQLite indexes on demand
- `GET /metrics` — live query counts, abstention rate, avg latency, retries, and query-type breakdown

Example request:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Compare NEVI 97% charger uptime with CHG-ERR-714 lockouts","mode":"agentic_hybrid_rerank","top_k":5}'
```

### Streamlit Interactive Explorer
```powershell
streamlit run app/streamlit_app.py
```
Inspect query routing decisions, step-by-step LangGraph node latencies, cited chunks, and run side-by-side comparisons of all 4 retrieval modes.

### Docker Compose
```bash
docker compose up --build
```
Starts both FastAPI (`:8000`) and Streamlit (`:8501`).

---

## Colab GPU Open-Source Quantization Benchmark

[notebooks/colab_opensource_quant_benchmark.ipynb](notebooks/colab_opensource_quant_benchmark.ipynb) benchmarks open-source Hugging Face LLMs (e.g., `Qwen/Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, `Mistral-7B-Instruct`) across **FP16**, **INT8**, and **4-bit NF4 (`bitsandbytes`)** on the exact same `golden_qa.jsonl` dataset — measuring peak VRAM, tokens/sec, latency, citation grounding, keyword coverage, and abstention accuracy. *(Requires a Google Colab T4/L4/A100 GPU runtime; no results are pre-filled.)*

---

## Project Structure

```text
hybrid-agentic-rag/
├── app/streamlit_app.py                  # Interactive Streamlit explorer
├── data/
│   ├── corpus/{fintech,healthcare,ecommerce,ev_mobility}/  # 24 curated docs
│   └── eval/golden_qa.jsonl              # 36 golden QA items across 5 slices
├── docs/assets/                          # Generated matplotlib benchmark charts
├── notebooks/colab_opensource_quant_benchmark.ipynb  # Colab GPU quant benchmark
├── results/                              # benchmark_results.json & summary.csv
├── scripts/run_benchmark.py              # Reproducible benchmark runner
├── src/hybrid_rag/
│   ├── api.py, cli.py, config.py, schemas.py
│   ├── ingest.py, embeddings.py, retrievers.py, reranker.py
│   ├── providers.py, verifier.py, graph.py, evals.py, plots.py
├── tests/                                # 18 pytest unit & integration tests
├── .github/workflows/ci.yml              # Ruff + pytest + benchmark CI
├── Dockerfile & docker-compose.yml
└── pyproject.toml
```

---

## Engineering Decisions & Design Trade-offs
1. **Why Hybrid RRF beats single retrievers in enterprise settings**: BM25 preserves exact identifiers (`ERR-4092`, `CPT-99214`, `SKU-EV-8840`) that dense embeddings smooth away, while dense representations capture paraphrased intent (`"freezing winter"` ↔ `"ambient temperature -7°C"`) where lexical overlap drops (`MRR 0.7812 → 0.8750`).
2. **Real bug caught via evaluation**: An initial sentence-splitting regex detached trailing `[doc#chunk]` citations from their preceding claim, driving measured Citation Grounding near zero and triggering constant rewrite retries (1.78/query). Fixing the regex immediately restored grounding to `1.0000` and dropped retry latency by >2x.
3. **Abstention calibration & query expansion tradeoff**: Lowering `MIN_EVIDENCE_SCORE` (0.20) let hybrid fusion answer out-of-scope prompts; calibrating to 0.34 from the score distribution raised `hybrid_rrf` abstention accuracy from 0.8333 → 0.9444 while exposing how aggressive query expansion can slightly boost borderline out-of-scope scores.
4. **Zero-cost reproducibility**: Decoupling embedding, reranker, and LLM interfaces behind clean protocols enables offline CI regression testing on CPU while supporting plug-in OpenAI/Gemini/Claude/Hugging Face deployments in production.

---

## Limitations & Scope for Improvement

Being transparent about what this version does **not** yet cover highlights the next engineering iterations:
- **Small, clean evaluation corpus (24 docs / 67 chunks, 36 QA pairs)**: `Recall@5` saturates at `1.0000` across all retrievers. *Next step:* Scale evaluation to 1,000+ noisy multi-format enterprise PDFs/tables (e.g., BEIR/FinanceBench/PubMedQA subsets) so retrieval differentiation is much sharper.
- **Offline CPU defaults vs. neural embeddings & frontier LLMs**: Default benchmarks ran with `tfidf_svd`, a heuristic cross-feature reranker, and `local_extractive` synthesis (zero API keys needed). *Next step:* Run comparative benchmarks using `sentence-transformers`, cross-encoder rerankers (`bge-reranker-v2-m3`), and Gemini/OpenAI/Claude + quantized open-source LLMs (via the included Colab notebook).
- **Lexical grounding vs. semantic entailment (NLI)**: Citation verification currently validates `[doc_id#chunk]` presence and lexical overlap rather than using an NLI/LLM-as-a-judge faithfulness grader. *Next step:* Add DeBERTa-NLI / RAGAS-style claim-entailment scoring and adversarial hallucination tests.
- **Abstention calibration under query rewrite**: Adaptive retry expansion can occasionally raise overlap scores on borderline out-of-scope queries (`q31`, `q32`, `q36`). *Next step:* Gate query rewrites with a dedicated out-of-scope classifier trained on held-out confidence scores.
- **Single-node JSON/SQLite index & no streaming/auth**: Designed for reproducible local/Docker demos rather than distributed multi-tenant scale. *Next step:* Add Qdrant/pgvector backend, SSE token streaming, API key auth, and OpenTelemetry tracing.
