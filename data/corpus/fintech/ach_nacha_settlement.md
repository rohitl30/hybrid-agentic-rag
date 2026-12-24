---
doc_id: fin-ach-05
title: ACH Processing, Same Day ACH Limits, and Nacha Return Codes
domain: fintech
section: payments_infrastructure
effective_date: 2025-01-01
version: 5.0
tags: [ach, nacha, same-day-ach, return-codes, r01, r10]
---

# ACH Processing, Same Day ACH Limits, and Nacha Return Codes

## Same Day ACH Caps and Windows
Nacha rules authorize Same Day ACH credits and debits up to $1,000,000 per individual transaction across three daily submission windows (10:30 AM ET, 2:45 PM ET, and 4:45 PM ET). International ACH transactions (IAT) are excluded from Same Day ACH eligibility and must route through standard next-day settlement batches.

## Common Return Codes and Merchant Remediation
Automated webhook handlers distinguish administrative, insufficient-funds, and unauthorized returns:
- `R01` (Insufficient Funds): eligible for up to two automated re-presentment attempts within 180 days of the original settlement date.
- `R10` (Customer Advises Not Authorized — Consumer): triggers an immediate stop to future debits on the mandate; disputes must be returned within 60 calendar days of settlement. Re-initiating an `R10` debit without fresh signed authorization violates Nacha rules.
- `R29` (Corporate Customer Advises Not Authorized): must be transmitted within 2 banking days of the original settlement date.

## Return Rate Threshold Monitoring
Originators must stay below three Nacha enforcement ceilings measured over rolling 60-day windows: 0.5% for unauthorized returns (`R05`, `R07`, `R10`, `R11`, `R29`), 3.0% for administrative returns, and 15.0% overall return rate. Breaching the unauthorized ceiling triggers mandatory remediation and potential ODFI suspension.
