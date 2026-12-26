# Feature dictionary — GraphShield AI

> Machine-generated from `src/graphshield/features/dictionary.py` — the
> single source of truth for the Phase 4 feature matrix. Do not edit by hand.

31 model features. All history features use events
**strictly before** the transaction timestamp (point-in-time engine).
Encoders are fitted on the training split only.

| Feature | Group | Formula | Availability | Leakage risk |
|---|---|---|---|---|
| `log_amount` | transaction_raw | log1p(amount) | at transaction time | none |
| `is_payment` | transaction_raw | 1 if type == PAYMENT else 0 | at transaction time | none |
| `hour_sin` | transaction_raw | sin(2*pi*hour_of_day/24), hour includes minutes | at transaction time | none |
| `hour_cos` | transaction_raw | cos(2*pi*hour_of_day/24) | at transaction time | none |
| `dow_sin` | transaction_raw | sin(2*pi*day_of_week/7) | at transaction time | none |
| `dow_cos` | transaction_raw | cos(2*pi*day_of_week/7) | at transaction time | none |
| `is_cross_border` | transaction_raw | 1 if origin_country != destination_country else 0 | at transaction time | none; degenerate (all-zero) on this single-country dataset |
| `acct_tx_count_5m` | account_history | count of source-account transactions in [t-5m, t), 0 (or -1.0 for share/mean sentinels) when no prior history | events strictly before the transaction timestamp | point-in-time engine; future events excluded by construction |
| `acct_tx_count_1h` | account_history | same as acct_tx_count_5m over 1 hour | events strictly before the transaction timestamp | point-in-time engine |
| `acct_tx_count_24h` | account_history | same as acct_tx_count_5m over 24 hours | events strictly before the transaction timestamp | point-in-time engine |
| `acct_in_count_24h` | account_history | inbound (destination-role) count in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `acct_out_count_24h` | account_history | outbound (source-role) count in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `acct_in_amount_24h` | account_history | sum of inbound amounts in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `acct_out_amount_24h` | account_history | sum of outbound amounts in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `acct_unique_counterparties_24h` | account_history | distinct counterparties in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `acct_avg_amount` | account_history | mean amount over all prior source-account transactions | events strictly before the transaction timestamp | point-in-time engine |
| `acct_in_share_24h` | account_history | in_amount/(in_amount+out_amount) over [t-24h, t); -1.0 when no history | events strictly before the transaction timestamp | point-in-time engine |
| `acct_age_days` | account_history | floor((t - account.opened_at) / 1 day) | registry attribute + transaction timestamp | none |
| `acct_device_count_hist` | account_history | distinct devices used by the source account in prior transactions | events strictly before the transaction timestamp | point-in-time engine |
| `dest_in_count_24h` | account_history | inbound count of the destination account in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `dest_in_amount_24h` | account_history | sum of inbound amounts of the destination account in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `acct_shared_device_count_hist` | graph_history | distinct other accounts that used any device the source account used before t (shared-device exposure) | events strictly before the transaction timestamp | point-in-time engine; computed from prior usage only |
| `device_account_count_hist` | graph_history | distinct accounts observed on this device before t | events strictly before the transaction timestamp | point-in-time engine |
| `device_tx_count_24h` | device_history | transactions observed on this device in [t-24h, t) | events strictly before the transaction timestamp | point-in-time engine |
| `device_age_days` | entity_static | devices.csv device_age_days registry attribute | static registry attribute | none (relative age, no absolute timestamp to violate) |
| `merchant_tx_count_hist` | merchant_history | prior transactions paid to this merchant | events strictly before the transaction timestamp | point-in-time engine |
| `merchant_account_count_hist` | merchant_history | distinct source accounts that paid this merchant before t | events strictly before the transaction timestamp | point-in-time engine |
| `merchant_amount_mean_hist` | merchant_history | mean prior payment amount; -1.0 when no merchant or no history | events strictly before the transaction timestamp | point-in-time engine |
| `channel_enc` | encoded | label-encoded channel; encoder fitted on train split, unseen -> -1 | at transaction time | encoder never sees validation/test categories during fit |
| `merchant_size_enc` | encoded | label-encoded merchant_size (empty string when no merchant) | at transaction time | encoder fitted on train split only |
| `merchant_category_enc` | encoded | label-encoded merchant_category (empty string when no merchant) | at transaction time | encoder fitted on train split only |

## Forbidden columns

Never part of a model matrix (enforced by tests): `day_index`, `fraud_scenario`, `is_fraud`, `label`, `scenario_group_id`, `split`
