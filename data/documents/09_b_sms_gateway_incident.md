PROJECT: B TYPE: report DATE: 2026-01-27 TITLE: SMS Alert Latency Postmortem
Kaaval Relief Collective — Project B Comms Postmortem

Owner: Vikram Rao

Bulk SMS evacuation alerts were delayed by 45 minutes during regional cellular tower congestion on January 24. Relying on a single commercial SMS aggregator left ward coordinators without timely tide warnings. We resolved this by routing critical alerts over dual-SIM LoRa gateways paired with an offline-queued Telegram webhook relay.
