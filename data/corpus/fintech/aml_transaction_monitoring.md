---
doc_id: fin-aml-04
title: AML Transaction Monitoring and Suspicious Activity Reporting
domain: fintech
section: financial_crimes
effective_date: 2024-11-01
version: 2.0
tags: [aml, bsa, sar, structuring, monitoring]
---

# AML Transaction Monitoring and Suspicious Activity Reporting

## Structuring Detection and Cash Thresholds
Under the Bank Secrecy Act (BSA), financial institutions must detect attempts to evade Currency Transaction Report (CTR) thresholds of $10,000 in aggregate daily cash deposits. Monitoring rules flag rolling 72-hour deposit clusters between $8,000 and $9,999 across linked accounts, ATMs, or branches, as well as rapid pass-through wire activity where incoming funds depart within 24 hours.

## Alert Triage and SAR Filing Deadlines
Compliance investigators classify monitoring alerts into Level 1 triage (automated enrichment and false-positive dismissal) and Level 2 enhanced investigation. When suspicious activity is confirmed:
- File a Suspicious Activity Report (SAR) with FinCEN within 30 calendar days of initial detection of the suspicious facts.
- If no suspect is identified, an additional 30-day extension applies (60 calendar days maximum).
- Retain supporting case files and narratives for at least 5 years from the filing date.

Strictly avoid tipping off customers about SAR filings or internal investigative holds; external communications may cite only generic policy review notices.

## Model Tuning and False Positive Reduction
Quarterly threshold tuning evaluates precision, recall against known historical SARs, and alert volume per analyst. Above- and below-the-line testing ensures relaxed thresholds do not drop true suspicious typologies.
