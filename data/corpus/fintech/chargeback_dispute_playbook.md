---
doc_id: fin-chargeback-03
title: Chargeback Disputes and Visa Compelling Evidence 3.0 Playbook
domain: fintech
section: risk_operations
effective_date: 2025-01-15
version: 2.4
tags: [chargeback, visa-ce3, reason-codes, disputes, fraud]
---

# Chargeback Disputes and Visa Compelling Evidence 3.0 Playbook

## Core Reason Codes and Response Windows
Acquirers track dispute liabilities primarily across two high-volume categories:
- Reason Code `10.4` (Other Fraud — Card-Absent Environment): occurs when a cardholder denies authorizing an online or mobile purchase. Standard merchant representment window is 30 calendar days from the issuer dispute date.
- Reason Code `13.1` (Merchandise/Services Not Received): triggered when delivery fails, arrives after the promised date, or lacks carrier confirmation. Merchants must provide verifiable tracking showing delivery to the order shipping address.

## Visa Compelling Evidence 3.0 Eligibility
To shift liability back to the issuing bank on a Reason Code `10.4` dispute using Visa CE 3.0, the merchant must submit at least two prior undisputed transactions settled between 120 and 365 days before the disputed transaction. Both historical transactions must share the same payment credential and match at least two data elements with the disputed order, one of which must be either the IP address or device ID.

## Pre-Arbitration Escalation Policy
Analysts decline to fight disputes below $25 when network arbitration fees exceed the ticket size, unless the account shows organized friendly-fraud velocity. All evidence packets are assembled in PDF format with timestamped server logs, AVS/CVV match flags, and customer support transcripts.
