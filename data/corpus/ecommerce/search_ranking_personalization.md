---
doc_id: ecm-search-05
title: E-Commerce Search Ranking, Hybrid Retrieval, and Cold-Start Boost
domain: ecommerce
section: discovery_ml
effective_date: 2025-02-15
version: 4.2
tags: [search, hybrid-retrieval, ltr, personalization, cold-start]
---

# E-Commerce Search Ranking, Hybrid Retrieval, and Cold-Start Boost

## Two-Stage Hybrid Product Retrieval
The storefront search service executes parallel lexical retrieval (BM25 over exact titles, brand names, model numbers, and SKU codes) and dense semantic retrieval (bi-encoder embeddings over product descriptions and customer review summaries). Candidate sets fuse via Reciprocal Rank Fusion (`RRF`, `k=60`) to retain exact part-number hits alongside paraphrased shopper intent such as "lightweight waterproof trail shoes."

## Learning-to-Rank (LTR) Reranking Signals
Top 200 fused candidates pass through a gradient-boosted LTR reranker scoring click-through rate, conversion rate, price competitiveness, shipping speed, real-time stock depth, and user session affinities. Out-of-stock SKUs receive a hard demotion factor so in-stock substitutes surface above unavailable items unless explicitly filtered.

## Cold-Start SKU Exploration
Newly launched products lacking historical interaction logs receive a bounded Thompson-sampling exploration boost for their first 14 days or 500 impressions. Guardrails prevent cold-start boosts from displacing the top 3 exact-match brand results.
