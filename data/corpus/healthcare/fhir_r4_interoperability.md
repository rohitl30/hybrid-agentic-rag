---
doc_id: hlt-fhir-01
title: HL7 FHIR R4 Interoperability and CMS-0057-F APIs
domain: healthcare
section: interoperability
effective_date: 2025-01-01
version: 2.3
tags: [fhir, cms-0057-f, prior-auth, smart-on-fhir, hl7]
---

# HL7 FHIR R4 Interoperability and CMS-0057-F APIs

## Payer Interoperability Mandates
The `CMS-0057-F` Interoperability and Prior Authorization final rule requires impacted payers (including Medicare Advantage, Medicaid managed care, and QHP issuers) to expose standardized HL7 FHIR R4 APIs. The core technical endpoints include the Patient Access API, Provider Access API, Payer-to-Payer Data Exchange API, and Prior Authorization API.

## Electronic Prior Authorization Implementation
Implementations follow the Da Vinci Implementation Guides—specifically Coverage Requirements Discovery (CRD), Documentation Templates and Rules (DTR), and Prior Authorization Support (PAS). By January 1, 2027, APIs must return structured pending, approved, or denied statuses along with explicit clinical denial reasons in machine-readable `ClaimResponse` resources.

## Authentication and Audit Logging
Third-party clinical applications authenticate via SMART on FHIR using OAuth 2.0 and OpenID Connect with short-lived access tokens (maximum 60-minute lifetime). Every PHI read transaction logs the requesting client ID, practitioner NPI, patient identifier, FHIR resource scope, and UTC timestamp in immutable audit storage.
