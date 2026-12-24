---
doc_id: ev-battery-02
title: Battery Thermal Management, NMC vs LFP Chemistry, and Derating
domain: ev_mobility
section: powertrain_engineering
effective_date: 2025-01-12
version: 2.9
tags: [battery, nmc, lfp, thermal, soh, c-rate]
---

# Battery Thermal Management, NMC vs LFP Chemistry, and Derating

## Chemistry Characteristics: NMC vs LFP
Electric vehicle fleets balance energy density against cycle longevity across two dominant cathode chemistries:
- **NMC (Nickel Manganese Cobalt)**: higher gravimetric energy density for long-range passenger trims and cold-weather performance, with optimal daily charging cap recommended at 80% State of Charge (SoC) to curb calendar and cycle aging.
- **LFP (Lithium Iron Phosphate)**: superior thermal stability, lower cobalt supply risk, and longer cycle life; regular charging to 100% SoC once weekly helps the Battery Management System (BMS) recalibrate its flat open-circuit voltage curve.

## Thermal Windows and Charging Derating
Liquid-cooled packs target an optimal DC fast-charging cell temperature window of 25°C to 40°C. Below 10°C, the BMS restricts maximum C-rate to avoid lithium plating and triggers active preconditioning when navigating to a charger. Above 48°C, charging current steps down linearly to prevent accelerated SEI layer growth and protect pack State of Health (SoH).

## Cooling Loop Architecture
Dual-loop glycol-water chillers decouple cabin HVAC demands from high-voltage battery cooling while scavenging waste heat from the traction inverter during sub-freezing commutes.
