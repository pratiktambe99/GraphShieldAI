# Baseline Model Report (Phase 5)

_Generated 2026-12-26T18:42:22+00:00_

Synthetic data only — experimental PoC. Accuracy is reported but never the headline metric; prevalence and sample counts accompany every split.

## Reproducibility

- Git commit: `c55a44628c7807056a02876e5f61cf02a793c41e`
- Dataset: `data\generated`
- Config: `configs\baselines.json`

## Split: validation

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | P@K | R@K | Threshold | Fraud caught | Prevalence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.3273 | 0.6696 | 0.0097 | 0.9091 | 0.0192 | 0.9262 | 0.2200 | 0.3333 | 0.500 | 120/132 | 0.0099 |
| xgboost | 0.8228 | 0.9777 | 0.8772 | 0.7576 | 0.8130 | 0.0011 | 0.5400 | 0.8182 | 0.408 | 100/132 | 0.0099 |
| mlp | 0.8015 | 0.9795 | 0.9100 | 0.6894 | 0.7845 | 0.0007 | 0.5350 | 0.8106 | 0.990 | 91/132 | 0.0099 |

K (analyst review capacity) = 200; samples = 13351, fraud = 132.

## Split: test

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | P@K | R@K | Threshold | Fraud caught | Prevalence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0.3965 | 0.7186 | 0.0149 | 0.9506 | 0.0293 | 0.9365 | 0.4800 | 0.3951 | 0.500 | 231/243 | 0.0147 |
| xgboost | 0.7689 | 0.9568 | 0.8684 | 0.6790 | 0.7621 | 0.0015 | 0.8400 | 0.6914 | 0.408 | 165/243 | 0.0147 |
| mlp | 0.7757 | 0.9566 | 0.8941 | 0.6255 | 0.7361 | 0.0011 | 0.8200 | 0.6749 | 0.990 | 152/243 | 0.0147 |

K (analyst review capacity) = 200; samples = 16550, fraud = 243.

## Per-scenario recall (test split, frozen thresholds)

| Model | Scenario | Fraud | Caught | Recall |
|---|---|---|---|---|
| rules | account_takeover | 80 | 78 | 0.975 |
| rules | money_mule | 20 | 18 | 0.900 |
| rules | rapid_layering | 45 | 41 | 0.911 |
| rules | shared_device | 48 | 46 | 0.958 |
| rules | suspicious_merchant | 50 | 48 | 0.960 |
| xgboost | account_takeover | 80 | 59 | 0.738 |
| xgboost | money_mule | 20 | 20 | 1.000 |
| xgboost | rapid_layering | 45 | 44 | 0.978 |
| xgboost | shared_device | 48 | 2 | 0.042 |
| xgboost | suspicious_merchant | 50 | 40 | 0.800 |
| mlp | account_takeover | 80 | 58 | 0.725 |
| mlp | money_mule | 20 | 11 | 0.550 |
| mlp | rapid_layering | 45 | 42 | 0.933 |
| mlp | shared_device | 48 | 1 | 0.021 |
| mlp | suspicious_merchant | 50 | 40 | 0.800 |
