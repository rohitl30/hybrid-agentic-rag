---
doc_id: fin-kyc-06
title: KYC, Customer Due Diligence, and Beneficial Ownership Verification
domain: fintech
section: security_compliance
effective_date: 2025-02-10
version: 3.1
tags: [kyc, cip, cdd, beneficial-ownership, pep]
---

# KYC, Customer Due Diligence, and Beneficial Ownership Verification

## Consumer Identity Verification (CIP)
During account onboarding, Customer Identification Program (CIP) controls capture four baseline fields: legal name, date of birth, residential street address (PO boxes are rejected for primary verification), and taxpayer identification number (SSN or ITIN for U.S. persons). Documentary fallback requires a government-issued photo ID validated via liveness selfie checks when non-documentary bureau matching scores fall below 0.78.

## Business Onboarding and Beneficial Ownership
For legal entity accounts, Customer Due Diligence (CDD) rules require identifying every natural person who directly or indirectly owns 25% or more of the company's equity interests, plus at least one individual exercising substantial control (such as CEO, CFO, or managing member).

Entity verification cross-checks Secretary of State registries, EIN confirmation letters (CP 575 or 147C), and OFAC sanctions watchlists before enabling outbound wires or card issuing.

## Risk Tiering and Enhanced Due Diligence
Accounts linked to Politically Exposed Persons (PEPs), money service businesses, or high-risk jurisdictions enter Enhanced Due Diligence (EDD). High-risk accounts undergo annual refresh reviews with source-of-wealth attestation, whereas standard low-risk accounts refresh every three years or upon material profile change.
