---
doc_id: ecm-returns-02
title: Returns, Refunds, Restocking Fees, and Abuse Detection
domain: ecommerce
section: customer_operations
effective_date: 2025-02-01
version: 2.8
tags: [returns, rma, refunds, ref-904, fraud, wardrobing]
---

# Returns, Refunds, Restocking Fees, and Abuse Detection

## Return Windows and Restocking Policy
Standard catalog items qualify for a 30-day Return Merchandise Authorization (RMA) window starting from the carrier delivery timestamp. Opened consumer electronics incur a 15% restocking fee unless returned as defective or damaged in transit, while hygiene-sealed personal care goods and customized items are non-returnable.

Loyalty tier members receive instant refunds upon carrier drop-off scan for orders under $150; higher-value returns await warehouse inspection within 3 business days of receipt.

## Return Abuse Signals and Code REF-904
Automated risk scoring evaluates accounts for wardrobing (repeated worn apparel returns), empty-box claims, and serial-number swaps. Accounts exceeding a 45% return ratio over 6 rolling orders or exhibiting mismatched parcel weight variance above 20% receive review code `REF-904`. Under `REF-904`:
- Instant drop-off refunds are suspended and converted to post-inspection store credit or original-tender refund.
- Warehouse staff capture unboxing video and verify IMEI or SKU serial tags against outbound packing logs.
- Repeat confirmed fraud leads to account-level return restrictions with manual support appeal options.
