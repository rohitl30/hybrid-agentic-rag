---
doc_id: hlt-rpm-05
title: Remote Patient Monitoring (RPM) Billing and Clinical Escalation
domain: healthcare
section: digital_health
effective_date: 2025-01-01
version: 1.9
tags: [rpm, cpt-99454, cpt-99457, telehealth, escalation]
---

# Remote Patient Monitoring (RPM) Billing and Clinical Escalation

## Device Transmission and Billing Thresholds
Remote Patient Monitoring programs deploy FDA-cleared cellular or Bluetooth biometric devices (blood pressure cuffs, pulse oximeters, weight scales, glucometers) for chronic disease management. Key Medicare reimbursement codes require:
- `CPT-99453`: one-time device setup and patient education billed after initial onboarding.
- `CPT-99454`: monthly device supply and automated data transmission, requiring at least **16 distinct calendar days** of transmitted readings within a 30-day billing period.
- `CPT-99457`: first 20 minutes of clinical staff interactive communication and care management time per calendar month (must include at least one live interactive audio/video exchange).

## Alert Escalation Protocol
Incoming biometric readings route through automated triage rules:
- **Red critical alert** (e.g., systolic BP >= 180 mmHg or SpO2 <= 88%): nurse callback within 15 minutes, repeat reading verification, and immediate EMS guidance if symptomatic.
- **Amber warning alert** (e.g., 3 lb weight gain in 24 hours for heart failure): care coordinator outreach within 4 business hours to review diuretic adherence and sodium intake.

## Patient Consent and Privacy
Written or documented verbal consent must be renewed annually, confirming that patients understand applicable copays and data transmission schedules.
