---
doc_id: hlt-hipaa-02
title: HIPAA De-Identification, BAA Controls, and Breach Notification
domain: healthcare
section: privacy_security
effective_date: 2024-10-15
version: 4.0
tags: [hipaa, safe-harbor, expert-determination, phi, breach]
---

# HIPAA De-Identification, BAA Controls, and Breach Notification

## Two Paths to De-Identification
Protected Health Information (PHI) falls outside HIPAA Privacy Rule restrictions once properly de-identified under one of two legal standards:
- **Safe Harbor Method**: removes all 18 specified identifier categories, including full names, street addresses, dates more granular than a year (ages over 89 must be aggregated into a single 90+ category), telephone numbers, medical record numbers, and device serial numbers. Only the first three digits of a ZIP code may remain if the combined area contains more than 20,000 people; otherwise substitute `000`.
- **Expert Determination Method**: a qualified statistician documents using scientific principles that the risk of re-identifying an individual is "very small," considering dataset uniqueness and external linkage sources.

## Breach Notification Timelines
Under the HIPAA Breach Notification Rule, covered entities must notify affected individuals without unreasonable delay and no later than 60 calendar days after discovering a breach of unsecured PHI. Breaches impacting 500 or more residents in a state or jurisdiction additionally require prompt notification to prominent media outlets and the HHS Secretary within the same 60-day window.

## Business Associate Agreements
Cloud storage hosts, analytics platforms, and LLM inference vendors touching ePHI must execute a signed Business Associate Agreement (BAA) before any production data ingestion. Zero-data-retention inference endpoints are mandatory for generative AI assistants processing clinical notes.
