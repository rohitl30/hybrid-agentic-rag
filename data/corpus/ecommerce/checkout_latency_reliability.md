---
doc_id: ecm-checkout-06
title: Checkout Reliability, Idempotency Keys, and Latency Budgets
domain: ecommerce
section: platform_sre
effective_date: 2025-01-25
version: 2.6
tags: [checkout, idempotency, latency, circuit-breaker, p99]
---

# Checkout Reliability, Idempotency Keys, and Latency Budgets

## Preventing Double Charges with Idempotency Keys
Every checkout submission carries a client-generated UUIDv4 `Idempotency-Key` header persisted with a unique database constraint and 24-hour TTL. Duplicate retries arising from mobile network drops return the cached response payload of the original payment intent rather than submitting a second authorization to the payment gateway.

## Latency SLOs and Circuit Breakers
End-to-end checkout placement enforces a strict P99 latency budget of 850 milliseconds across downstream services:
- Tax calculation: 120 ms timeout with cached jurisdiction fallback rate during provider outages.
- Shipping rate quote: 150 ms timeout with flat-rate contingency table fallback.
- Payment gateway authorization: 450 ms target, hard timeout 2,500 ms before entering asynchronous pending review.

Circuit breakers trip open when error rates exceed 25% over a rolling 30-second window (minimum 20 requests), routing traffic to the secondary payment acquirer via automatic failover and alerting on-call SREs within 60 seconds.
