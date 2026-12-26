# Data dictionary — GraphShield AI synthetic dataset

Migrated from the starter package during Phase 1. All files are written by
`python scripts/generate_data.py` under the output directory (default
`data/generated/`). Synthetic data only — no real customer information.

## Raw entities (`raw/`)

- `customers.csv`: customer segment, country, tenure and coarse age band.
  `created_at` is derived from `customer_tenure_days` (same random draw).
- `accounts.csv`: account owner, account type, age, status and opening timestamp.
- `devices.csv`: device type, operating system and age.
- `merchants.csv`: merchant category, size and country.
- `account_devices.csv`: observed account-device links and first-seen timestamp.
  **Temporal caveat:** `first_seen_at` is the earliest observed usage across the
  whole window; the *existence* of a link is derived from all usage, so
  downstream point-in-time code must only treat a link as known from its
  first-seen time onward (enforced in the graph layer, Phase 3).

## Transactions (`raw/transactions.csv`)

Transaction ID, timestamp, relative hour (`step_hour`), type, amount, source
account, destination account or merchant, device, channel and country fields.

- For `TRANSFER`, `destination_account_id` is populated and `merchant_id` is null.
- For `PAYMENT`, `merchant_id` is populated and `destination_account_id` is null.
- `is_fraud`, `fraud_scenario` and `scenario_group_id` are deliberately absent
  (validator enforces this).

## Labels (`labels/`) — never model inputs

- `transaction_labels.csv`: binary `is_fraud` and `label_available_at`
  (transaction time + configured delay, default 24h).
- `fraud_scenario_ground_truth.csv`: fraud scenario and synthetic scenario
  group ID for positive transactions only.

Do not merge these label files into the model feature matrix. Join them only to
create supervised targets and evaluate predictions.

## Graph edges (`processed/edges.csv`)

Typed relationships:

- `customer --OWNS--> account` (no timestamp; known reference data)
- `account --INITIATES--> transaction`
- `transaction --TRANSFERS_TO--> account`
- `transaction --PAID_TO--> merchant`
- `transaction --USES_DEVICE--> device` (per transaction)
- `account --USES_DEVICE--> device` (historical relationship, timestamped
  `first_seen_at`)

Edges with timestamps must be filtered to information available at scoring
time during evaluation (Phase 3 leakage tests prove this).

## Splits (`splits/transaction_splits.csv`)

`transaction_id`, `day_index` (zero-based), and `split`
(`train`/`validation`/`test`) assigned by event time — never randomly.

## Manifest (`generation_manifest.json`)

Full config plus row counts, actual fraud prevalence, scenario counts, split
counts and split boundaries. The validator reconciles these against the files.