---
doc_id: ecm-oms-01
title: Order Fulfillment, Split Shipments, and ATP Inventory Reservation
domain: ecommerce
section: fulfillment
effective_date: 2025-01-10
version: 3.4
tags: [oms, atp, inventory, split-shipment, sla-nextday]
---

# Order Fulfillment, Split Shipments, and ATP Inventory Reservation

## Available-to-Promise (ATP) Inventory Locking
At checkout initiation, the Order Management System (OMS) places a soft ATP inventory hold for 10 minutes using atomic Redis Lua counters backed by the warehouse ledger. Once payment authorization succeeds, the hold converts to a hard allocation against the lowest-cost fulfillment node satisfying the promised delivery date.

Safety stock buffers withhold 5% of fast-moving SKU inventory (or minimum 3 units per warehouse) from web visibility to absorb cycle-count shrinkage and damaged-bin exceptions.

## Split Shipment Rules and SLA-NEXTDAY
When a multi-item cart cannot ship complete from one node, the routing optimizer allows up to two split shipments unless the customer chooses consolidated shipping at checkout. For orders tagged `SLA-NEXTDAY`, carriers must receive the physical parcel scan before the 19:00 local warehouse cutoff; late node allocations automatically reroute to the nearest regional air hub with expedited shipping surcharge absorbed by operations.

## Cancellation Window
Customers may self-cancel orders only before the warehouse status transitions to `PICK_STARTED`. After picking begins, cancellations convert to intercept requests or standard return merchandise authorizations upon delivery.
