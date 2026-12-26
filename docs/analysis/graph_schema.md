# Graph schema — GraphShield AI

> Machine-generated from `src/graphshield/graph/schema.py` — the single
> source of truth for Phase 3 graph construction. Do not edit by hand.

## Node types

| Type | Key column | Source file |
|---|---|---|
| `customer` | `customer_id` | `raw/customers.csv` |
| `account` | `account_id` | `raw/accounts.csv` |
| `device` | `device_id` | `raw/devices.csv` |
| `merchant` | `merchant_id` | `raw/merchants.csv` |
| `transaction` | `transaction_id` | `raw/transactions.csv` |

## Relation types

| Relation | Source → Target | Timestamped |
|---|---|---|
| `OWNS` | customer → account | no (static) |
| `INITIATES` | account → transaction | yes (point-in-time filtering required) |
| `TRANSFERS_TO` | transaction → account | yes (point-in-time filtering required) |
| `PAID_TO` | transaction → merchant | yes (point-in-time filtering required) |
| `USES_DEVICE` | transaction → device | yes (point-in-time filtering required) |
| `USES_DEVICE` (historical) | account → device | yes (first-seen time) |

## Integrity check

Referential-integrity validation against the dataset: ✅ PASSED (0 violations)
