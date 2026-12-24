---
doc_id: ecm-pricing-03
title: Dynamic Pricing Guardrails, Promotions, and MAP Floor Enforcement
domain: ecommerce
section: merchandising
effective_date: 2025-01-05
version: 2.1
tags: [pricing, promotions, map-floor, coupons, margin]
---

# Dynamic Pricing Guardrails, Promotions, and MAP Floor Enforcement

## Promotional Stacking Hierarchy
The promotion engine evaluates discounts in a strict deterministic sequence to prevent unintended compounding:
1. Category or catalog markdown prices apply first.
2. Item-level percentage or dollar-off coupons apply second (non-stackable within the same campaign group).
3. Cart-level threshold promotions (e.g., $20 off $150) apply third based on the post-item-discount subtotal.
4. Loyalty reward certificates and gift cards apply last as tender equivalents rather than price reductions.

## Minimum Advertised Price (MAP) and Margin Floors
Automated repricing models ingest competitor feeds every 60 minutes but cannot lower any displayed price below the brand's contractual Minimum Advertised Price (MAP) floor or the SKU gross margin floor of 12%. If a promotional code would breach the margin floor, the checkout service caps the discount and logs a `PRICE_FLOOR_GUARD` telemetry event for merchandising review.

## Price Protection Policy
Customers may request a one-time price adjustment within 14 calendar days of purchase if the exact same SKU drops in price on the storefront, excluding flash clearance events and bundle offers.
