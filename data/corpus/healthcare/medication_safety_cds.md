---
doc_id: hlt-medsafety-06
title: Medication Safety, CDS Alert Fatigue, and Barcode Administration
domain: healthcare
section: clinical_operations
effective_date: 2024-12-01
version: 2.5
tags: [medication-safety, cds, bcma, alert-fatigue, err-rx-218]
---

# Medication Safety, CDS Alert Fatigue, and Barcode Administration

## Reducing Clinical Decision Support Alert Fatigue
Excessive low-severity drug-drug interaction pop-ups lead clinicians to override alerts habitually, increasing the chance of missing lethal prescribing errors. Pharmacy governance committees classify alerts into three tiers:
- Tier 1 (hard stop): life-threatening contraindications and severe anaphylactic allergies requiring pharmacy verification.
- Tier 2 (interruptive warning): major renal dosing adjustments and QT-prolongation pairs requiring coded override rationale.
- Tier 3 (passive informational): minor interactions surfaced silently inside the order summary panel without blocking sign-off.

Annual alert tuning retires rules with override rates exceeding 90% when chart reviews show no associated adverse drug events.

## Barcode Medication Administration (BCMA) Error ERR-RX-218
At the bedside, nurses scan both the patient wristband and unit-dose medication barcode to enforce the Five Rights (right patient, drug, dose, route, time). When a scan returns `ERR-RX-218` (formulary mismatch or unreadable 2D DataMatrix), staff must halt administration, photograph the packaging if damaged, and request a verified replacement barcode from the inpatient pharmacy—never bypass scanning with manual override keys except during documented life-saving code events.
