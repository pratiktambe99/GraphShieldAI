# Data Quality Report — GraphShield AI (Phase 1)

- **Dataset:** `data\generated`
- **Generated:** 2026-12-26T16:57:41+00:00
- **Overall:** ✅ PASSED (30/30 checks)

## Checks

| Check | Result | Detail |
|---|---|---|
| `files_present` | ✅ | all expected files exist |
| `unique_customers_ids` | ✅ | 0 duplicate customer_id values |
| `unique_accounts_ids` | ✅ | 0 duplicate account_id values |
| `unique_devices_ids` | ✅ | 0 duplicate device_id values |
| `unique_merchants_ids` | ✅ | 0 duplicate merchant_id values |
| `unique_transactions_ids` | ✅ | 0 duplicate transaction_id values |
| `unique_labels_ids` | ✅ | 0 duplicate transaction_id values |
| `unique_splits_ids` | ✅ | 0 duplicate transaction_id values |
| `accounts_reference_customers` | ✅ | 0 accounts reference unknown customers |
| `transactions_reference_accounts` | ✅ | 0 transactions reference unknown source accounts |
| `transactions_reference_destination_accounts` | ✅ | 0 unknown destination accounts |
| `transactions_reference_merchants` | ✅ | 0 unknown merchants |
| `transactions_reference_devices` | ✅ | 0 unknown devices |
| `account_devices_referential_integrity` | ✅ | 0 invalid account-device links |
| `transactions_timestamps_parse` | ✅ | 0 unparseable timestamps |
| `transactions_within_time_range` | ✅ | 0 timestamps outside configured window |
| `label_timestamps_parse` | ✅ | all label_available_at values parse as UTC |
| `labels_available_after_transaction` | ✅ | 0 labels available before their transaction |
| `amounts_positive_finite` | ✅ | 0 non-positive or non-finite amounts |
| `transfers_have_destination` | ✅ | all TRANSFER rows have destination account and no merchant |
| `payments_have_merchant` | ✅ | all PAYMENT rows have merchant and no destination account |
| `no_labels_in_transaction_features` | ✅ | forbidden columns in transactions.csv: [] |
| `no_labels_in_edges` | ✅ | forbidden columns in edges.csv: [] |
| `ground_truth_only_fraud` | ✅ | ground-truth file covers only fraud-labelled transactions |
| `ground_truth_one_row_per_fraud_tx` | ✅ | 0 duplicate ground-truth rows |
| `splits_cover_all_transactions` | ✅ | 100000 vs 100000 transactions |
| `splits_chronological` | ✅ | split rank never decreases as time advances |
| `edges_relations_valid` | ✅ | all relations valid |
| `edges_targets_exist` | ✅ | 0 edges reference non-existent targets |
| `manifest_counts_match_files` | ✅ | manifest counts equal recomputed file counts |

## Statistics

| Metric | Value |
|---|---|
| Rows | {'customers': 10000, 'accounts': 15000, 'devices': 3000, 'merchants': 2000, 'transactions': 100000, 'labels': 100000, 'ground_truth': 1000, 'edges': 333210, 'account_device_relationships': 18210, 'splits': 100000} |
| Fraud prevalence (actual) | 0.01 |
| Split distribution | {'train': 70099, 'test': 16550, 'validation': 13351} |
| Amount range | 20.0 – 118745.37 |
| Time range | 2025-01-01 00:01:06+00:00 → 2025-01-30 23:59:57+00:00 |

## Null counts (transactions.csv)

| Column | Nulls |
|---|---|
| `transaction_id` | 0 |
| `timestamp` | 0 |
| `step_hour` | 0 |
| `type` | 0 |
| `amount` | 0 |
| `source_account_id` | 0 |
| `destination_account_id` | 44846 |
| `merchant_id` | 55154 |
| `device_id` | 0 |
| `channel` | 0 |
| `currency` | 0 |
| `origin_country` | 0 |
| `destination_country` | 0 |

> Synthetic data only. This report is machine-generated; re-run
> `python scripts/run_data_quality.py` to reproduce.
