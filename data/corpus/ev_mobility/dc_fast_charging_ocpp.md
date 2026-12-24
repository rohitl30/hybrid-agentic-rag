---
doc_id: ev-charging-01
title: DC Fast Charging, OCPP 2.0.1, and ISO 15118 Plug & Charge
domain: ev_mobility
section: charging_infrastructure
effective_date: 2025-02-01
version: 3.1
tags: [ocpp, iso15118, plug-and-charge, ccs, nacs, chg-err-714]
---

# DC Fast Charging, OCPP 2.0.1, and ISO 15118 Plug & Charge

## Protocol Stack and Connector Standards
Modern public DC fast chargers communicate with the Charging Station Management System (CSMS) over `OCPP 2.0.1` using TLS 1.3 WebSockets and structured device model telemetry. Vehicle-to-charger authentication supports `ISO 15118` Plug & Charge via X.509 contract certificates stored in the EV, enabling automatic session authorization without RFID cards or mobile apps across both CCS1 and NACS (SAE J3400) connectors.

## Fault Code CHG-ERR-714 Isolation Failure
Before closing high-voltage contactors, DC chargers execute a cable insulation resistance test up to 1,000 V DC. If resistance drops below safety thresholds due to moisture ingress or damaged pin insulation, the unit aborts charging and emits `CHG-ERR-714`:
- Lock out the affected connector immediately from public app booking.
- Dispatch a field technician with a megohmmeter to inspect cable gaskets, liquid-cooling lines, and holster drain ports.
- Do not remotely clear `CHG-ERR-714` more than once without verified physical inspection.
