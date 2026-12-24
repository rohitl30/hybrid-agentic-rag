---
doc_id: ev-nevi-06
title: Public Charger Uptime Standards and NEVI 97% Compliance Formula
domain: ev_mobility
section: charging_infrastructure
effective_date: 2025-01-01
version: 2.4
tags: [nevi, uptime, sla, reliability, maintenance]
---

# Public Charger Uptime Standards and NEVI 97% Compliance Formula

## NEVI 97% Annual Uptime Requirement
Under the U.S. National Electric Vehicle Infrastructure (NEVI) program, federally funded DC fast-charging ports must sustain at least **97% annual uptime** calculated independently per charging port on a rolling 12-month basis. A port is classified as "up" only when its hardware and software are operational, networked to the CSMS, and capable of dispensing energy upon valid payment authentication.

## Formula and Excluded Downtime
Annual uptime equals `(525,600 - downtime_minutes + excluded_minutes) / 525,600 * 100`. Permitted exclusions are strictly limited to:
- Utility grid power outages verified by utility incident logs.
- Scheduled preventative maintenance windows announced at least 48 hours in advance (capped at 4 hours per quarter).
- External vandalism, extreme weather disasters, or cellular carrier backhaul outages outside the operator's control.

## Maintenance Dispatch SLA
Critical outages blocking charging sessions require automated ticket creation within 5 minutes and on-site technician dispatch within 48 hours to preserve federal compliance and minimize driver stranding.
