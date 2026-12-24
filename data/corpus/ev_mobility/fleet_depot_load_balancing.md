---
doc_id: ev-fleet-03
title: Fleet Depot Dynamic Load Balancing and V2G Tariffs
domain: ev_mobility
section: fleet_energy
effective_date: 2025-01-18
version: 2.2
tags: [dlm, v2g, fleet, demand-charges, tou-tariffs]
---

# Fleet Depot Dynamic Load Balancing and V2G Tariffs

## Dynamic Load Management (DLM)
Commercial EV depots often operate under fixed utility transformer ceilings (for example, 1.5 MW) that cannot simultaneously run twenty 150 kW DC chargers at full nameplate output. Dynamic Load Management continuously reallocates power every 10 seconds based on vehicle departure deadlines, current SoC, and route energy requirements—prioritizing early-departure delivery vans while throttling overnight vehicles without sacrificing readiness.

## Time-of-Use Optimization and Demand Charge Shaving
Utility commercial tariffs impose steep peak demand charges measured over the highest 15-minute rolling average kW interval each billing month. Pairing depot charging schedules with stationary battery energy storage systems (BESS) shaves peak spikes and shifts bulk charging into off-peak overnight Time-of-Use (TOU) pricing windows.

## Vehicle-to-Grid (V2G) Guardrails
Bi-directional V2G discharge events only enroll vehicles with at least 40% excess SoC above next-day route needs and terminate before battery degradation warranties risk accelerated cycle throughput.
