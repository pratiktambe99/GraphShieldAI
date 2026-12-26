# GNN Experiment Report (Phase 6)

_Generated 2026-12-26T19:17:01+00:00_

Synthetic data only — experimental PoC. Accuracy is reported but never the headline metric; prevalence and sample counts accompany every split.

## Reproducibility

- Git commit: `b6bedafb642a0fd9d036e5db02e263580883dcbf`
- Dataset: `data\generated`
- Config: `configs\gnns.json`

## Split: validation

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | P@K | R@K | Threshold | Fraud caught | Prevalence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gnn_sage | 0.9645 | 0.9995 | 0.9426 | 0.8712 | 0.9055 | 0.0005 | 0.6400 | 0.9697 | 0.921 | 115/132 | 0.0099 |
| gnn_rgcn | 0.9253 | 0.9978 | 0.9231 | 0.8182 | 0.8675 | 0.0007 | 0.6150 | 0.9318 | 0.911 | 108/132 | 0.0099 |
| gnn_sage_no_device | 0.9099 | 0.9900 | 0.9187 | 0.8561 | 0.8863 | 0.0008 | 0.6000 | 0.9091 | 0.904 | 113/132 | 0.0099 |

K (analyst review capacity) = 200; samples = 13351, fraud = 132.

## Split: test

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | P@K | R@K | Threshold | Fraud caught | Prevalence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gnn_sage | 0.9775 | 0.9996 | 0.9511 | 0.8807 | 0.9145 | 0.0007 | 0.9750 | 0.8025 | 0.921 | 214/243 | 0.0147 |
| gnn_rgcn | 0.9433 | 0.9988 | 0.9406 | 0.7819 | 0.8539 | 0.0007 | 0.9400 | 0.7737 | 0.911 | 190/243 | 0.0147 |
| gnn_sage_no_device | 0.8564 | 0.9767 | 0.8109 | 0.7942 | 0.8025 | 0.0028 | 0.9100 | 0.7490 | 0.904 | 193/243 | 0.0147 |

K (analyst review capacity) = 200; samples = 16550, fraud = 243.

## Per-scenario recall (test split, frozen thresholds)

| Model | Scenario | Fraud | Caught | Recall |
|---|---|---|---|---|
| gnn_sage | account_takeover | 80 | 80 | 1.000 |
| gnn_sage | money_mule | 20 | 19 | 0.950 |
| gnn_sage | rapid_layering | 45 | 42 | 0.933 |
| gnn_sage | shared_device | 48 | 35 | 0.729 |
| gnn_sage | suspicious_merchant | 50 | 38 | 0.760 |
| gnn_rgcn | account_takeover | 80 | 78 | 0.975 |
| gnn_rgcn | money_mule | 20 | 20 | 1.000 |
| gnn_rgcn | rapid_layering | 45 | 41 | 0.911 |
| gnn_rgcn | shared_device | 48 | 25 | 0.521 |
| gnn_rgcn | suspicious_merchant | 50 | 26 | 0.520 |
| gnn_sage_no_device | account_takeover | 80 | 80 | 1.000 |
| gnn_sage_no_device | money_mule | 20 | 20 | 1.000 |
| gnn_sage_no_device | rapid_layering | 45 | 42 | 0.933 |
| gnn_sage_no_device | shared_device | 48 | 4 | 0.083 |
| gnn_sage_no_device | suspicious_merchant | 50 | 47 | 0.940 |

## Snapshot strategy (documented safe-snapshot option)

- Train snapshot as_of `2025-01-22T00:00:00+00:00`; validation `2025-01-26T00:00:00+00:00`; test on the full graph (test is the final window).
- Snapshots exclude nodes/edges observed after the cutoff (Phase 3 invariants); training never sees validation or test transactions.
- Within a split window, transactions may see edges up to the window end — consistent with the 24h label delay; no cross-window leakage.

## Error analysis (test split, frozen thresholds)

| Model | Missed fraud | Mean score (missed) | Mean score (caught) |
|---|---|---|---|
| gnn_sage | 29 | 0.4043 | 0.9948 |
| gnn_rgcn | 53 | 0.4520 | 0.9898 |
| gnn_sage_no_device | 50 | 0.3895 | 0.9953 |

Missed-fraud mean scores well below the frozen threshold indicate the model ranks those frauds low overall; near-threshold misses would indicate boundary calibration issues instead.
