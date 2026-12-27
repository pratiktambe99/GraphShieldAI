# Investigation Report (Phase 7)

Model `gnn_sage` (Phase 6) scored the **validation** split on the snapshot with cutoff `2025-01-26T00:00:00+00:00`. Frozen threshold **0.9213** was read from Phase 6 metrics — it was never re-selected here.

## Summary

- Transactions scored: **13,351**
- Alerts at/above threshold: **122** (115 fraud, 7 to review as likely false positives)
- Evidence rules enabled: amount_spike, cross_border_high_value, layering_chain, new_device, shared_device, velocity
- Neighbourhood bounds: 2 hops, 40 nodes, 10 per type

## Evidence frequency

| Evidence type | Alerts with this evidence | Fraud share |
|---|---|---|
| amount_spike | 80 | 97.50% |
| layering_chain | 18 | 100.00% |
| new_device | 42 | 95.24% |
| shared_device | 102 | 94.12% |
| velocity | 15 | 100.00% |

## Alert walkthroughs

Ground-truth labels below are for *reporting only* — the model and the evidence rules never see them.

### True positive with shared-device evidence: `TXN_000070121` (score 1.0000)

Ground-truth label: **fraud** (used for reporting only — never visible to the model or the evidence rules).

Risk band **HIGH** against frozen threshold 0.9213; requires investigation: true.

**Evidence (fact-derived, with provenance):**

- `new_device` (severity 0.5): Account ACC_0014565 first used device DEV_001742 0.04 days before the transaction (first seen 2025-01-21 23:06:00+00:00)
  - provenance: account:ACC_0014565, device:DEV_001742; observed_at: 2025-01-22 00:06:00+00:00
- `shared_device` (severity 0.9): Device DEV_001742 (MOBILE) was used by 7 distinct accounts as of 2025-01-22 00:06:00+00:00
  - provenance: device:DEV_001742, account:ACC_0002170, account:ACC_0002751, account:ACC_0003684, account:ACC_0006436, account:ACC_0014110, account:ACC_0014565, account:ACC_0014977; observed_at: 2025-01-22 00:06:00+00:00
- `velocity` (severity 0.7): Account ACC_0014565 initiated 7 transactions totalling 36166.60 within 24 hours ending 2025-01-22 00:06:00+00:00
  - provenance: account:ACC_0014565, transaction:TXN_000069968, transaction:TXN_000069993, transaction:TXN_000070000, transaction:TXN_000070026, transaction:TXN_000070047, transaction:TXN_000070100, transaction:TXN_000070121; observed_at: 2025-01-22 00:06:00+00:00

**Neighbourhood (25 nodes, bounded):** account:ACC_0014166, account:ACC_0014565, device:DEV_001742, account:ACC_0002170, account:ACC_0002751, account:ACC_0003684, account:ACC_0006436, account:ACC_0014110, account:ACC_0014977, customer:CUST_0003271, customer:CUST_0003952, device:DEV_001871 ...

### Other fraud pattern: `TXN_000070138` (score 1.0000)

Ground-truth label: **fraud** (used for reporting only — never visible to the model or the evidence rules).

Risk band **HIGH** against frozen threshold 0.9213; requires investigation: true.

**Evidence (fact-derived, with provenance):**

- `new_device` (severity 0.5): Account ACC_0014565 first used device DEV_001742 0.05 days before the transaction (first seen 2025-01-21 23:06:00+00:00)
  - provenance: account:ACC_0014565, device:DEV_001742; observed_at: 2025-01-22 00:14:00+00:00
- `shared_device` (severity 0.9): Device DEV_001742 (MOBILE) was used by 7 distinct accounts as of 2025-01-22 00:14:00+00:00
  - provenance: device:DEV_001742, account:ACC_0002170, account:ACC_0002751, account:ACC_0003684, account:ACC_0006436, account:ACC_0014110, account:ACC_0014565, account:ACC_0014977; observed_at: 2025-01-22 00:14:00+00:00
- `velocity` (severity 0.7): Account ACC_0014565 initiated 8 transactions totalling 38438.62 within 24 hours ending 2025-01-22 00:14:00+00:00
  - provenance: account:ACC_0014565, transaction:TXN_000069968, transaction:TXN_000069993, transaction:TXN_000070000, transaction:TXN_000070026, transaction:TXN_000070047, transaction:TXN_000070100, transaction:TXN_000070121, transaction:TXN_000070138; observed_at: 2025-01-22 00:14:00+00:00

**Neighbourhood (24 nodes, bounded):** account:ACC_0010296, account:ACC_0014565, device:DEV_001742, account:ACC_0002170, account:ACC_0002751, account:ACC_0003684, account:ACC_0006436, account:ACC_0014110, account:ACC_0014977, customer:CUST_0003952, customer:CUST_0007594, device:DEV_000426 ...

### False positive (review candidate): `TXN_000078398` (score 0.9929)

Ground-truth label: **legitimate** (used for reporting only — never visible to the model or the evidence rules).

Risk band **HIGH** against frozen threshold 0.9213; requires investigation: true.

**Evidence (fact-derived, with provenance):**

- `amount_spike` (severity 0.6): Amount 4279.11 is 4.7x the prior mean 911.12 over 3 transactions by account ACC_0003816
  - provenance: account:ACC_0003816; observed_at: 2025-01-24 11:55:45+00:00

**Neighbourhood (16 nodes, bounded):** account:ACC_0003816, device:DEV_000330, merchant:MER_001499, account:ACC_0006301, customer:CUST_0003652, device:DEV_001350, transaction:TXN_000017256, transaction:TXN_000025014, transaction:TXN_000042575, transaction:TXN_000045118, transaction:TXN_000053677, transaction:TXN_000078406 ...

## Ranked paths for the top alert

Transaction `TXN_000070121`:

- Shared-device paths: ACC_0014565 → DEV_001742 → ACC_0014110; ACC_0014565 → DEV_001742 → ACC_0006436; ACC_0014565 → DEV_001742 → ACC_0003684; ACC_0014565 → DEV_001742 → ACC_0002751; ACC_0014565 → DEV_001742 → ACC_0014977
- Transfer chains: none

## Review workflow

Every alert starts as `NEW`. A reviewer moves it to `IN_REVIEW`, then to `CLEARED` or `CONFIRMED_FRAUD` via `graphshield.investigation.ReviewStore` (`artifacts/alerts/review_status.json`). Illegal transitions raise — the workflow is auditable, not advisory.

## Anti-fabrication guarantees

- Every evidence description interpolates only values stored in its `facts` dict; tests re-derive each number from facts (`tests/investigation/`).
- Evidence reads only the point-in-time snapshot: a transaction after the cutoff has no attribute row and cannot be cited.
- No LLM generates evidence text; GNNExplainer-style explainers are a deferred evaluation item, not a source of facts.
