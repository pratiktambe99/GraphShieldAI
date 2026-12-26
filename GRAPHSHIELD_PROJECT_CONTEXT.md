# GraphShield AI — Project Context, Architecture, Plan & Engineering Instructions

> **Purpose of this document:** This is the authoritative project brief for a local coding assistant (Qwen or another coding model) helping build GraphShield AI. Read it before making changes. Treat it as the source of truth for the product goal, technical direction, constraints, milestones, and quality bar. Do not try to implement the entire project in one response. Work incrementally, inspect the existing repository first, and keep the implementation runnable after every milestone.

**Project name:** GraphShield AI  
**Project type:** Independent portfolio / engineering proof of concept (PoC)  
**Primary domain:** Financial transaction fraud detection  
**Primary ML approach:** Heterogeneous Graph Neural Networks (GNNs)  
**Primary cloud:** AWS (Mumbai region, `ap-south-1`, subject to service/instance availability)  
**Local development target:** Windows 11, PowerShell, Python 3.11, NVIDIA GPU where supported  
**Cloud budget envelope:** Approximately USD 200 of available AWS balance/credits; the credit type, expiry, eligible services and actual balance must be verified in the AWS account before spending. This is not a hard spending cap.

---

## 1. Executive Summary

GraphShield AI is an enterprise-style, graph-based financial fraud detection platform. It models customers, accounts, transactions, devices and merchants as a heterogeneous temporal graph. A transaction-level classifier uses both the transaction's own attributes and its historical graph neighbourhood to estimate fraud risk.

The platform should demonstrate the complete machine-learning lifecycle:

1. Reproducible synthetic banking data generation.
2. Data validation, data profiling and graph construction.
3. Point-in-time feature engineering and temporal graph preparation.
4. Tabular baselines and GNN implementation.
5. Imbalanced classification evaluation and model comparison.
6. Investigation evidence and graph-neighbourhood visualisation.
7. Local API and dashboard.
8. AWS data storage, managed processing/training, model registry and temporary inference deployment.
9. CI/CD, infrastructure as code, observability, security and cost-aware teardown.

The central technical question is:

> Can relational information in a financial transaction network improve the prioritisation of suspicious transactions compared with traditional tabular models, when evaluated with a realistic chronological split and strict prevention of temporal leakage?

This is an experimental PoC using synthetic data. It is **not** a validated bank fraud product, proof of real-world fraud prevalence, or evidence of production banking experience.

## 2. Product Goals and Non-Goals

### Goals

- Build a credible, inspectable GNN application with a clear financial use case.
- Implement GraphSAGE-style heterogeneous message passing and an R-GCN comparison, rather than only calling a prebuilt fraud API.
- Compare GNNs fairly with XGBoost and an MLP baseline.
- Make temporal leakage prevention a first-class engineering requirement.
- Provide transaction-level risk scores plus inspectable supporting graph evidence.
- Deploy a real cloud workflow on AWS while controlling spend.
- Produce repeatable experiments, tests, reports, architecture documents and deployment evidence.

### Non-goals for the first version

- Connecting to real bank systems or real customer information.
- Automatically blocking transactions or making final fraud determinations.
- Claiming regulatory approval, bank-grade validation, or real-world fraud reduction.
- Building a continuously running, highly available production service.
- Starting with Neptune, Kinesis, NAT Gateway, multi-region infrastructure, or a permanently running endpoint.
- Using an LLM to invent explanations for model outputs.

## 3. Intended User and Product Workflow

The intended user is a fraud/risk analyst or ML engineer investigating suspicious transactions.

Expected workflow:

1. A transaction record is submitted to the scoring API.
2. The service validates the request and retrieves the relevant, time-valid graph context.
3. Feature transformations are applied using the same versioned preprocessing used in training.
4. The model returns a fraud-risk score and model version.
5. The investigation component retrieves relevant connected entities and rule-based evidence.
6. The dashboard displays the transaction, score, connected accounts/devices/merchants, and evidence.
7. A human analyst decides whether to investigate, close or escalate the alert.

A risk score is a model output, not proof of fraud. Any risk category or threshold must be calibrated on validation data and documented.

## 4. Domain Model and Graph Schema

### 4.1 Node types

The initial graph has five node types:

| Node type | ID example | Representative attributes |
|---|---|---|
| `customer` | `CUST_00001` | customer segment, country code, tenure days, age band, created timestamp |
| `account` | `ACC_00001` | account type, account age, status, opened timestamp, owning customer |
| `transaction` | `TXN_000001` | amount, transaction type, timestamp, channel, currency, origin/destination country |
| `device` | `DEV_00001` | device type, operating system, age in days |
| `merchant` | `MER_00001` | merchant category, size, country code |

IDs must be stable, unique within their entity type, and mapped to integer indices using encoders persisted with the model artifacts. Never assume string IDs are contiguous integers.

### 4.2 Directed relation types

Use explicit typed relations in PyTorch Geometric `HeteroData` (exact relation names may be normalized to snake_case):

| Source node | Relation | Destination node | Meaning |
|---|---|---|---|
| `customer` | `owns` | `account` | Customer owns account |
| `account` | `initiates` | `transaction` | Account initiates transaction |
| `transaction` | `transfers_to` | `account` | Transfer transaction destination |
| `transaction` | `paid_to` | `merchant` | Payment transaction merchant |
| `account` | `uses` | `device` | Account is associated with device |

Add explicit reverse relation types for message passing where appropriate, such as `rev_owns`, `rev_initiates`, `rev_transfers_to`, `rev_paid_to`, and `rev_uses`. Reverse edges must preserve the original event timestamp and must not create duplicate business events in feature aggregates.

For transaction rows, destination can be an account or a merchant. Do not fabricate a merchant link for a transfer or an account link for a merchant payment. Enforce relation consistency with transaction type and available IDs.

### 4.3 Edge attributes

Where useful, retain event timestamp and safe relation attributes. For account-device associations, retain first-seen time and relationship type. Edge timestamps are critical for temporal filtering. Avoid storing labels or fraud-scenario values on graph edges used by the model.

### 4.4 Prediction target

The primary task is **binary transaction-node classification**:

- Target entity: `transaction` node.
- Target label: `is_fraud` from a separate label table.
- Output: fraud score in `[0, 1]`.
- Optional output: risk band derived from a validation-selected threshold or review-capacity policy.

Do not mix the fraud-scenario classification task into the primary objective. Fraud scenario is ground truth metadata for analysis and stratified reporting only, not a model input.

## 5. Synthetic Dataset Strategy

### 5.1 Why synthetic data

The primary dataset is intentionally synthetic so that the project can control the entity relationships, ground truth and known fraud scenarios. This enables reproducible experiments and a complete heterogeneous graph. Synthetic patterns are a test environment, not a substitute for real banking validation.

A public dataset (for example PaySim or Elliptic) may be used later as an independent benchmark/adaptation exercise. Do not merge different datasets into one training set without a separate data harmonisation design. PaySim and Elliptic have different transaction domains and feature semantics.

### 5.2 Initial generation configuration

The current development target is:

| Entity / property | Initial target |
|---|---:|
| Customers | 10,000 |
| Accounts | 15,000 |
| Devices | 3,000 |
| Merchants | 2,000 |
| Transactions | 100,000 |
| Simulation duration | 30 days |
| Initial fraud prevalence | 1% |
| Random seed | 42 |
| Label delay | 24 hours |
| Training end | Day 21 (exclusive) |
| Validation end | Day 25 (exclusive) |

All values must be configurable. Do not hardcode them inside generator/model modules.

### 5.3 Fraud scenarios

The generator should implement five scenario families. A scenario may create multiple correlated transactions; scenario counts and transaction label counts must be clearly distinguished.

1. **Account takeover:** unusual device association and abnormal transaction activity for an account.
2. **Money mule:** multiple accounts send funds to an intermediary account, which subsequently distributes funds.
3. **Rapid layering:** funds move through a short sequence of accounts over a narrow time interval.
4. **Shared-device coordination:** several accounts use a common device in a concentrated period, with suspicious coordinated activity. Legitimate shared devices must also exist in normal data.
5. **Suspicious merchant relationship:** multiple accounts show unusual or coordinated patterns involving a merchant or merchant group.

Generate normal behaviour with plausible variation: salary-like credits, recurring payments, ordinary merchant reuse, household device sharing, business payments, transfers and variable transaction amounts. Avoid making every fraud scenario detectable through a single obvious field.

The generator should include configurable label noise or ambiguous scenarios in a controlled way only after basic validation. If label noise is enabled, document its exact semantics.

### 5.4 Ground truth separation

Keep these separate from model feature tables:

- `is_fraud` label.
- `fraud_scenario`.
- `scenario_group_id`.
- Generator-only flags, pattern IDs or internal scenario metadata.

The current starter follows this principle by storing labels under `labels/` and keeping them out of transaction features and graph edges. Do not weaken this separation.

### 5.5 Existing starter artifacts

A synthetic data starter and an initial 100k dataset were already created in the previous ChatGPT work. They may be available locally as:

- `graphshield_synthetic_data_starter.zip`
- `graphshield_synthetic_dataset_100k.zip`

Inspect the actual downloaded/extracted files before relying on them. Do not assume a particular path. The starter package currently has a generator under `src/graphshield_data/generator.py`, an entry point `generate_data.py`, `configs/dev.json`, tests, a README and a data dictionary. The package needs to be migrated/refactored into the main repository structure described later.

The generated dataset manifest reports these initial counts:

- 10,000 customers
- 15,000 accounts
- 3,000 devices
- 2,000 merchants
- 100,000 transactions
- 1,000 labelled fraud transactions
- 333,213 typed edges
- 18,213 account-device relationships

Initial scenario allocation in the manifest: account takeover 220, money mule 220, rapid layering 200, shared device 180, suspicious merchant 180. Treat these as generated scenario counts from this simulator, not observed real-world frequencies.

The manifest reports chronological split counts: train 70,053; validation 13,354; test 16,593. These need not be exactly 70/15/15 because the split is based on time boundaries and transaction distribution. Recompute and report exact counts/prevalence from the actual files during validation. Never copy metrics into a report without recomputing them.

Current generated CSV columns:

- `customers.csv`: `customer_id`, `customer_segment`, `country_code`, `customer_tenure_days`, `age_band`, `created_at`
- `accounts.csv`: `account_id`, `customer_id`, `account_type`, `account_age_days`, `account_status`, `opened_at`
- `devices.csv`: `device_id`, `device_type`, `operating_system`, `device_age_days`
- `merchants.csv`: `merchant_id`, `merchant_category`, `merchant_size`, `country_code`
- `account_devices.csv`: `account_id`, `device_id`, `first_seen_at`, `relationship_type`
- `transactions.csv`: `transaction_id`, `timestamp`, `step_hour`, `type`, `amount`, `source_account_id`, `destination_account_id`, `merchant_id`, `device_id`, `channel`, `currency`, `origin_country`, `destination_country`
- `transaction_labels.csv`: `transaction_id`, `is_fraud`, `timestamp`, `label_available_at`
- `fraud_scenario_ground_truth.csv`: `transaction_id`, `fraud_scenario`, `scenario_group_id`
- `edges.csv`: `source_type`, `source_id`, `relation`, `target_type`, `target_id`, `timestamp`
- `transaction_splits.csv`: `transaction_id`, `day_index`, `split`

Before training, audit this starter's generator for data validity, scenario realism, reproducibility, and leakage. Passing starter unit tests is not sufficient evidence of model validity.

## 6. Data Quality and Validation Requirements

Implement validation before graph construction. At minimum:

- Every transaction ID is unique.
- Every referenced account, device and merchant exists when required.
- Every account references an existing customer.
- Every account-device relation references known IDs.
- Timestamps parse consistently and use UTC internally.
- Transaction amount is finite and non-negative (unless a documented transaction type permits another convention).
- Transaction type matches destination fields (transfer vs merchant payment).
- No duplicate business events unless intentionally modelled.
- Fraud labels join one-to-one to transaction IDs.
- Scenario ground truth is separate from model input features.
- Split assignment is deterministic and chronological.
- No future event is included in a historical aggregate.
- Dataset counts and class prevalence reconcile across manifest and data files.

Create a data-quality report with record counts, null counts, duplicate counts, invalid foreign-key counts, timestamp range, transaction type counts, label prevalence, fraud-scenario counts and split distributions.

## 7. Temporal Integrity and Leakage Prevention (Critical)

This is the most important modelling constraint. A GNN is only meaningful if the graph available to a prediction reflects what was knowable at that time.

### 7.1 Point-in-time rule

For a transaction `t` at timestamp `T`, historical context may use only events and labels available by the prediction time. Never use:

- Transactions with timestamps after `T`.
- Fraud labels whose `label_available_at` is after `T`.
- Aggregates calculated over the full dataset when those aggregates include future events.
- Future device associations or future merchant relationships.
- Scenario names, group IDs, generator flags or direct label encodings.

The target transaction's own observable request attributes (such as its amount, type, timestamp, source and destination) can be used for its prediction. Its fraud label cannot. If its known entity links are represented in the query graph, clearly distinguish those query edges from historical context edges.

### 7.2 Splitting

Use chronological train/validation/test boundaries, never a random transaction split for the headline result. Fit encoders, scalers, imputers and feature-selection logic on training data only. Apply those fitted transformations to validation/test.

Use the supplied `transaction_splits.csv` as an initial split proposal, but recompute boundaries and validate that no transaction is assigned to the wrong period. Report counts and fraud prevalence for each split.

### 7.3 Graph snapshot strategy

Design a clear point-in-time graph-building and neighbourhood-sampling API. A correct implementation may use temporal neighbour sampling or per-cutoff snapshots. A simple static full-period graph is **not acceptable** for final evaluation if it exposes future edges to earlier transactions.

For a scalable prototype, consider chronological batches or query-time subgraphs where a seed transaction gets only history available at its timestamp. Document the exact semantics and trade-offs. If a simplified snapshot is used for a development smoke test, label it as such and do not report its metric as a leakage-safe final result.

### 7.4 Label availability

Use `label_available_at` to model delayed confirmation. Historical fraud-neighbour features may only aggregate labels that were available by the prediction timestamp. For the initial model, it is safer to omit historical label features until a point-in-time test proves they are correct.

### 7.5 Leakage audit

Add tests proving that:

- Changing a future transaction does not change an earlier transaction's features/neighbourhood.
- Changing a future fraud label does not change an earlier prediction input.
- Label/scenario columns never appear in the model feature matrix.
- Scalers and encoders are fit only on training data.
- Train/validation/test are chronological and non-overlapping.

## 8. Feature Engineering Strategy

Use raw transaction features and historical graph-derived features. Maintain a feature dictionary documenting name, type, formula, availability time and leakage risk.

### 8.1 Transaction features

Examples:

- `log_amount` (use a numerically safe `log1p` transform for non-negative amount).
- Transaction type.
- Hour-of-day and day-of-week cyclical encodings.
- Channel.
- Currency.
- Origin/destination country indicators where appropriate.
- Amount deviation from source account's historical behaviour.

### 8.2 Account historical features

Compute only from transactions before the target time:

- Transaction counts in 5-minute, 1-hour and 24-hour windows.
- Incoming and outgoing counts/amounts.
- Unique counterparties.
- Average/median transaction value.
- Incoming/outgoing ratio.
- Account age at transaction time.
- Historical device count.

### 8.3 Device and merchant features

- Number of accounts associated with device as of the target time.
- Device age and first-seen recency.
- Merchant historical transaction volume and unique accounts.
- Merchant category and size.
- Historical amount distribution.

### 8.4 Structural graph features

Potential features include degree, two-hop neighbourhood size, shared-device count, counterparty concentration, PageRank/centrality and community indicators. They must be computed on the point-in-time graph, not the final graph.

Do not add all features blindly. Start with a small, auditable set, perform ablations and compare results.

## 9. ML Experiment Strategy

### 9.1 Baselines

1. **Rule baseline:** simple documented velocity/shared-device heuristics. This is a sanity check, not the main model.
2. **XGBoost:** tabular transaction plus point-in-time graph features.
3. **MLP:** same tabular features to isolate the value of neural feature learning.

### 9.2 GNN models

**Primary model: Heterogeneous GraphSAGE**

- Use PyTorch and PyTorch Geometric.
- Represent typed nodes and relations using `HeteroData`.
- Use relation-aware neighbourhood aggregation (for example `HeteroConv` with `SAGEConv`, or an equivalent explicit hetero architecture).
- Generate transaction node embeddings and pass them through a binary classification head.
- Support mini-batch or sampled-neighbour training as graph size grows.

**Comparison model: R-GCN**

- Implement relation-specific transformations.
- It may use a homogeneous node-index space with relation IDs or a carefully designed heterogeneous adaptation.
- Document how typed node features are aligned and how relation IDs are assigned.

Do not claim to have implemented R-GCN if the code only calls GraphSAGE. Make model classes, configs and experiment names unambiguous.

### 9.3 Training practices

- Seed Python, NumPy and PyTorch where feasible.
- Record data version/hash, configuration, Git commit, model hyperparameters, hardware and package versions.
- Use class-weighted loss or focal loss only after inspecting imbalance and validating its effect.
- Use early stopping based on validation PR-AUC or a documented business metric.
- Use gradient clipping if needed; log training loss and validation metrics.
- Avoid overfitting via extensive hyperparameter tuning on the test set.
- Keep the test set for the final locked evaluation.

### 9.4 Evaluation metrics

Accuracy must not be the headline metric.

Report:

- PR-AUC (primary ranking metric under class imbalance).
- ROC-AUC (secondary ranking metric).
- Precision, recall and F1 at a validation-selected threshold.
- Precision@K and Recall@K for a defined analyst review capacity.
- Confusion matrix and false-positive rate.
- Calibration (if probabilities are presented as probabilities).
- Inference latency and throughput for a documented setup.
- Performance by fraud scenario, time period and relevant subgroups where the synthetic data supports it.

Always report prevalence and sample counts beside metrics. Never invent or promise a target performance number. If a GNN does not outperform XGBoost, report that honestly and analyse why.

## 10. Investigation and Explainability Layer

The investigation layer must separate model output from supporting evidence.

For each scored transaction, return:

- Transaction ID.
- Fraud score.
- Model name/version.
- Risk band or review decision rule and its configured threshold.
- A bounded list of relevant neighbouring entities.
- Evidence derived from actual graph/data facts (for example, device shared by N accounts as of time T, or high outgoing velocity in a stated window).
- Evidence timestamps and provenance where possible.

Start with transparent rule-based evidence extraction from the point-in-time neighbourhood. Later evaluate GNNExplainer or another explanation technique. Do not say attention scores prove causality. Do not let an LLM fabricate evidence; any future narrative assistant must be grounded in structured evidence and cite the evidence IDs it uses.

## 11. Application Design

### 11.1 Backend

Use FastAPI with Pydantic request/response schemas and structured logging.

Initial endpoints:

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness/health |
| `POST` | `/transactions/score` | Score a transaction request or existing transaction ID |
| `GET` | `/transactions/{transaction_id}` | Transaction information |
| `GET` | `/transactions/{transaction_id}/graph` | Point-in-time neighbourhood |
| `GET` | `/alerts` | High-risk predictions |
| `GET` | `/models` | Model metadata/version |
| `GET` | `/metrics` | Evaluation/operational summary |

The score endpoint must not accept or trust a caller-supplied fraud label. Validate IDs and schema, handle missing entities, and return clear 4xx/5xx errors without exposing secrets or stack traces.

Example response shape (illustrative only):

```json
{
  "transaction_id": "TXN_000123",
  "fraud_score": 0.82,
  "risk_category": "HIGH",
  "model_name": "hetero_graphsage",
  "model_version": "0.1.0",
  "evidence": [
    {
      "evidence_type": "shared_device",
      "description": "The source account's device is associated with multiple accounts.",
      "observed_at": "2025-01-10T10:00:00Z"
    }
  ],
  "requires_investigation": true
}
```

The example score is not an actual model result.

### 11.2 Frontend

Use React + TypeScript + Tailwind (or another documented React component system). Aim for a clean enterprise security/financial risk analytics interface, not a generic template.

Screens:

1. Overview: transaction volume, alerts, risk distribution, recent activity.
2. Transaction scoring: submit/select transaction and inspect output.
3. Graph explorer: navigate customers, accounts, transactions, devices and merchants.
4. Investigation centre: alert queue, connected evidence and review status.
5. Model monitoring: model version, evaluation metrics, input/score trends and operational health.

All dashboard values must come from the API or a clearly identified static demo fixture. Do not hardcode fake KPIs and present them as live results.

## 12. Target Repository Structure

Use a `src/` package layout and keep modules small with clear responsibilities. Build files incrementally; empty placeholder modules are not required.

```text
GraphShield-AI/
├── README.md
├── GRAPHSHIELD_PROJECT_CONTEXT.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── .env.example
├── docker-compose.yml
├── configs/
│   ├── dev.json
│   ├── data_generation.yaml
│   ├── graph.yaml
│   ├── model.yaml
│   └── aws.yaml
├── data/
│   ├── raw/                 # ignored by Git
│   ├── processed/            # ignored by Git
│   ├── splits/               # ignored by Git
│   └── README.md
├── src/
│   └── graphshield/
│       ├── __init__.py
│       ├── data/
│       │   ├── generator.py
│       │   ├── validator.py
│       │   └── loader.py
│       ├── graph/
│       │   ├── schema.py
│       │   ├── construction.py
│       │   ├── temporal_graph.py
│       │   └── sampling.py
│       ├── features/
│       │   ├── transaction_features.py
│       │   ├── account_features.py
│       │   └── graph_features.py
│       ├── models/
│       │   ├── baselines/
│       │   ├── graphsage/
│       │   └── rgcn/
│       ├── training/
│       ├── evaluation/
│       ├── investigation/
│       ├── inference/
│       └── common/
├── app/
│   ├── backend/
│   └── frontend/
├── pipelines/
│   ├── processing/
│   ├── training/
│   ├── evaluation/
│   └── registration/
├── infrastructure/
│   └── terraform/
│       ├── modules/
│       └── environments/dev/
├── docker/
├── scripts/
├── notebooks/                # exploration only; production logic goes in src/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── graph/
│   ├── models/
│   └── api/
├── docs/
│   ├── architecture/
│   ├── graph_schema/
│   ├── model_evaluation/
│   ├── security/
│   └── deployment/
├── artifacts/                # model artifacts/reports ignored by Git
└── .github/workflows/
```

Suggested module responsibilities:

- `data/generator.py`: synthetic entity/transaction creation and scenario orchestration.
- `data/validator.py`: schema, counts, foreign keys, timestamps and label checks.
- `graph/schema.py`: node types, edge types and relation metadata.
- `graph/construction.py`: turn source tables into typed graph structures.
- `graph/temporal_graph.py`: point-in-time graph snapshots/query-time graph context.
- `features/*`: feature creation with explicit cutoff timestamps.
- `models/*`: model definitions only; keep training loops elsewhere.
- `training/*`: training/evaluation orchestration and checkpointing.
- `evaluation/*`: metrics, threshold selection and report generation.
- `investigation/*`: evidence extraction and path/neighbourhood analysis.
- `inference/*`: shared preprocessing and scoring logic.

Keep large datasets, secrets, model weights, Terraform state and generated reports out of Git. Use `.gitignore` for `data/raw/`, `data/processed/`, `data/splits/`, `.env`, `.venv/`, `*.pt`, `*.pth`, `*.ckpt`, `artifacts/`, Terraform state and local logs. Commit small schema samples or synthetic fixtures only when safe and intentionally selected.

## 13. AWS Architecture and Deployment Strategy

### 13.1 Local-first policy

Perform data generation, profiling, graph construction, initial model development and most experiments locally. The local NVIDIA GPU may be used if the installed PyTorch/CUDA combination supports it. Verify with a small GPU smoke test; never assume CUDA is configured just because an NVIDIA GPU exists.

Use AWS to demonstrate managed cloud capabilities and end-to-end deployment, not to repeat every local experiment.

### 13.2 Initial AWS service set

| Service | Intended use | Priority |
|---|---|---|
| Amazon S3 | Raw/processed data and model artifacts | Essential |
| IAM | Least-privilege roles and access | Essential |
| SageMaker Processing | Managed graph/data preparation | Essential for cloud ML demo |
| SageMaker Training | Managed custom training jobs | Essential for cloud ML demo |
| SageMaker Pipelines | Orchestrate processing/training/evaluation | Essential for MLOps demonstration |
| SageMaker Model Registry | Versioning and approval | Essential for MLOps demonstration |
| SageMaker endpoint | Temporary online inference test | Essential for live deployment demo, temporary only |
| ECR | Store custom Docker images | As needed |
| CloudWatch | Logs, metrics and alarms | Essential |
| API Gateway + Lambda | Thin API/orchestration layer | Preferred API demo |
| DynamoDB | Optional point-in-time entity/edge/context store | Later extension |
| Glue Data Catalog + Athena | Catalog/query curated data | Optional/useful |
| SQS | Optional alert queue | Later extension |
| CloudFront/static hosting | Optional dashboard hosting | Later extension |
| Neptune | Optional graph database comparison | Not in MVP |

### 13.3 Cost-conscious inference design

A real GNN inference service requires graph neighbourhood context; sending only a flat transaction vector to a GNN endpoint is not sufficient.

For the first AWS demo, choose one of these explicitly documented approaches:

**Preferred low-complexity prototype:** package the trained model, encoders and a bounded graph-context artifact with the inference container. The handler retrieves a point-in-time subgraph for the request, builds the PyG input and scores the transaction. This is acceptable for a small static PoC if memory and latency are measured and the limitation is disclosed.

**Advanced extension:** store entity/edge context in DynamoDB and retrieve the relevant neighbourhood through a carefully designed query layer. Preserve timestamps and point-in-time semantics. This is more operationally realistic but increases development scope and read costs.

Do not silently load the full future graph into an endpoint and call the result online inference. The feature/graph context must be consistent with the training contract.

### 13.4 AWS pipeline

Target flow:

1. Upload versioned data to S3.
2. SageMaker Processing validates and builds graph/feature artifacts.
3. SageMaker Training runs the selected custom model container.
4. Evaluation job calculates metrics against the validation/test policy.
5. Quality gate checks approved validation criteria.
6. Register the model and metadata in Model Registry.
7. Require manual approval before deployment.
8. Deploy an endpoint temporarily for integration tests/demo.
9. API Gateway/Lambda or FastAPI calls the endpoint and returns a structured result.
10. CloudWatch captures service and inference logs/metrics.

### 13.5 Security controls

- Enable MFA on root and do not use root for routine work.
- Use least-privilege IAM roles.
- Prefer GitHub Actions OIDC over long-lived AWS access keys.
- Enable S3 Block Public Access and encryption.
- Avoid secrets in source code, notebooks, Docker images and Git history.
- Use Secrets Manager/SSM Parameter Store only when needed and account for costs.
- Restrict security-group ingress; do not expose database resources publicly.
- Keep model artifacts and logs access-controlled.
- Add request validation, timeouts, rate limiting and structured audit logs.
- Document data retention and deletion.

### 13.6 Budget guardrails

The available balance is approximately USD 200, but confirm the exact credit/balance type, expiry and eligible services in the AWS Billing console before provisioning. Do not assume a credit covers every service, tax or region.

Planning principles:

- Keep USD 60–80 unallocated as a reserve where possible.
- Do not target spending the full balance.
- Use short-lived SageMaker training and endpoint resources.
- Never leave a real-time SageMaker endpoint running overnight by default.
- Do not create NAT Gateways, permanent Neptune clusters, always-on EC2, public load balancers or multi-AZ resources for the MVP.
- Use the AWS Pricing Calculator with the actual Mumbai-region instance types and expected hours before applying Terraform.
- Configure actual/forecast budget notifications, but understand that alerts are not a guaranteed hard spending cap.
- Use project tags such as `project=graphshield-ai`, `environment=dev`, `managed_by=terraform`, and `owner=<non-sensitive-label>`.

**No paid AWS provisioning without explicit user approval.** The coding assistant may write Terraform and show `terraform plan`, but must not run `terraform apply`, create billable services, or enable deployment actions without direct approval from the user.

### 13.7 Cleanup policy

After every cloud test window:

- Delete SageMaker endpoints and endpoint configurations.
- Inspect and remove unused SageMaker models and image resources where appropriate.
- Confirm training/processing jobs are complete or stopped.
- Delete optional Neptune resources if created, including unintended retained snapshots where safe.
- Remove temporary DynamoDB tables/data if created.
- Remove temporary API Gateway/Lambda resources where not needed.
- Remove unused ECR images/repositories.
- Review CloudWatch log groups and retention.
- Remove unused S3 temporary data, incomplete multipart uploads and nonessential versions according to retention needs.
- Inspect NAT Gateways, VPC endpoints, Elastic IPs, load balancers and unattached EBS volumes.
- Run `terraform destroy` only after reviewing its plan and protecting artifacts that must be retained.
- Verify remaining resources manually in the AWS console and check billing/cost explorer after usage records update.

Export desired model reports, screenshots, model metadata and source data before deletion. Terraform destroy alone is not proof that every billable resource has been removed.

## 14. MLOps, CI/CD and Infrastructure as Code

### 14.1 Experiment tracking

Each experiment should record:

- Experiment/run ID.
- Git commit hash.
- Dataset version/hash and generation config.
- Temporal split boundaries.
- Feature set/version.
- Model architecture and hyperparameters.
- Random seed.
- Training environment and package versions.
- Validation metrics and selected threshold.
- Model artifact location.

SageMaker Experiments can be used in the cloud phase. A local CSV/JSON/MLflow-compatible tracker may be used during early local development, but use one consistent source of truth per experiment.

### 14.2 Model Registry metadata

Store model name/version, training data version, Git SHA, hyperparameters, evaluation report, validation metrics, inference schema and approval status.

### 14.3 GitHub Actions

Target workflows:

- Pull request: lint, type checks and unit tests.
- Main branch: integration tests and Docker build.
- Deployment workflow: show Terraform plan; require manual approval for apply/deployment.

Never place long-lived AWS access keys in repository secrets when OIDC can be used. Do not auto-deploy paid endpoints on every push in this low-budget project.

### 14.4 Terraform

Use reusable modules and separate environment configuration. Pin provider versions. Use remote state only if the added setup is justified; protect state because it may contain sensitive infrastructure metadata. Do not commit state files.

## 15. Testing Strategy and Acceptance Criteria

### Unit tests

- Data schemas, ID uniqueness and referential integrity.
- Fraud label separation.
- Feature transformations and categorical encoders.
- Graph relation construction and reverse-edge consistency.
- Temporal filters and point-in-time feature queries.
- Model forward pass, output shape and finite loss.
- Metrics and threshold calculation.
- API request/response validation.

### Integration tests

- Generated data -> validator -> graph builder.
- Graph/features -> baseline training -> evaluation report.
- Graph -> GNN training -> inference.
- Inference request -> neighbourhood retrieval -> model -> API response.
- Docker Compose local application startup.
- AWS pipeline smoke test and endpoint integration (only after explicit approval to provision).

### Acceptance gates

A milestone is not complete because code was written. It is complete only when:

1. The implementation exists in the repository.
2. Tests run and results are shown.
3. Data/outputs are inspected where relevant.
4. Commands to reproduce it are documented.
5. Known limitations are updated.
6. No fake metrics or unsupported deployment claims are added.

### Performance reporting

Report hardware, graph size, feature count, batch/sampling configuration and latency context. Do not compare local GPU metrics with AWS endpoint metrics without disclosing hardware and request setup.

## 16. Documentation and Portfolio Deliverables

Final repository should contain:

- Project README and setup instructions.
- Business problem statement and use-case assumptions.
- Graph schema diagram and data dictionary.
- Synthetic data generation methodology and configuration.
- Data-quality report.
- Leakage prevention design and tests.
- Model architecture notes (XGBoost, MLP, GraphSAGE, R-GCN).
- Evaluation report with PR curve, confusion matrix, threshold, Precision@K and Recall@K.
- Model card and limitations.
- API and dashboard documentation.
- AWS architecture diagram and Terraform instructions.
- Security and cost analysis.
- Deployment and full cleanup runbook.
- Screenshots or demo recording from an actually running application.

## 17. Resume and Professional Honesty

This is an independently developed portfolio/PoC unless it is formally assigned and performed as part of employment. Do not describe it as an LTTS customer project or production bank deployment without factual evidence and authorization.

Resume bullets may only claim capabilities that have actually been implemented and tested. Examples of claims that require evidence:

- Built and trained a heterogeneous GraphSAGE/R-GCN model.
- Implemented a leakage-safe temporal graph pipeline.
- Deployed a SageMaker endpoint and invoked it through an API.
- Implemented SageMaker Pipelines and Model Registry approval.
- Built a live dashboard connected to the deployed inference API.

Do not invent metrics such as fraud reduction, accuracy, processing throughput, production users or cost savings. Distinguish synthetic benchmark performance from real-world financial performance.

## 18. Development Roadmap and Milestones

Work in this order. Each phase must be testable before moving on.

### Phase 0 — Repository and environment

- Inspect the current repository and existing starter archives.
- Create the agreed folder layout.
- Create Python 3.11 virtual environment.
- Configure `pyproject.toml`, dependencies, formatting, linting and pytest.
- Verify Python, Git, Docker and optional CUDA setup.
- Create `.gitignore` and `.env.example`.

**Exit gate:** clean repository, environment report, import/test smoke checks.

### Phase 1 — Synthetic data generator integration

- Inspect and migrate the existing starter generator.
- Place code under `src/graphshield/data/`.
- Keep config in `configs/` and entry points in `scripts/`.
- Verify default 100k output and reproducibility with seed 42.
- Audit all outputs and document column definitions.
- Add data validation and quality report.

**Exit gate:** repeatable dataset, validator passes, manifest reconciles, no label leakage into raw feature files.

### Phase 2 — Exploratory analysis and graph schema

- Profile entity/transaction distributions.
- Inspect fraud scenario patterns and time distribution.
- Confirm node and relation semantics.
- Implement graph schema metadata and referential integrity checks.
- Visualise small subgraphs for manual review.

**Exit gate:** reviewed graph schema, data dictionary, graph counts and sample visualisation.

### Phase 3 — Temporal graph construction

- Build PyG `HeteroData` from source tables.
- Add reverse relations for message passing.
- Implement timestamp-aware graph context and seed transaction subgraph creation.
- Add temporal leakage tests.
- Save/reload mapping and graph artifacts.

**Exit gate:** graph construction is deterministic and point-in-time tests pass.

### Phase 4 — Feature engineering

- Implement transaction, account, device and merchant historical features.
- Fit encoders/scalers on training data only.
- Persist preprocessing artifacts.
- Perform feature leakage audit and feature ablations.

**Exit gate:** feature matrix has stable schema, correct timestamps, no label/scenario fields.

### Phase 5 — Baselines

- Build a transparent rule baseline.
- Train XGBoost and MLP.
- Select thresholds using validation data.
- Produce baseline metrics and reports.

**Exit gate:** reproducible baseline experiment with PR-AUC, precision/recall, Precision@K and confusion matrix.

### Phase 6 — GNN models

- Implement heterogeneous GraphSAGE.
- Implement R-GCN comparison.
- Use temporal sampled neighbourhoods or a documented safe snapshot strategy.
- Train, checkpoint, evaluate and compare against baselines.
- Perform ablations and error analysis.

**Exit gate:** reproducible GNN comparison; conclusions reflect actual measurements.

### Phase 7 — Investigation layer

- Build graph neighbourhood retrieval.
- Extract evidence from actual graph facts.
- Rank relevant connected entities/paths.
- Define alert record schema and review status.

**Exit gate:** investigator can inspect why a transaction was flagged without relying on fabricated explanation text.

### Phase 8 — Local backend and frontend

- Build FastAPI schemas and routes.
- Implement model loading and preprocessing contract.
- Implement React dashboard screens.
- Integrate dashboard with backend.
- Add tests, structured logs and Docker Compose.

**Exit gate:** full local end-to-end transaction scoring and investigation flow works.

### Phase 9 — AWS foundation and data lake

- Verify AWS credits, region, service availability and pricing.
- Configure IAM/CLI and budget alerts.
- Create Terraform modules.
- Create encrypted S3 bucket with Block Public Access and versioning.
- Upload versioned dataset.

**Exit gate:** approved Terraform plan, user-approved apply, secure S3 upload and verified cleanup plan.

### Phase 10 — Managed processing and training

- Build processing and training Docker images.
- Execute a small SageMaker Processing smoke test.
- Execute a small custom SageMaker Training Job.
- Store artifacts and logs in S3/CloudWatch.

**Exit gate:** cloud results are reproducible and cost/resource use is recorded.

### Phase 11 — SageMaker MLOps

- Build SageMaker Pipeline.
- Add evaluation and quality gates.
- Register model versions.
- Require manual approval for production-like promotion.

**Exit gate:** a pipeline execution and registered model are evidenced.

### Phase 12 — Cloud inference and application integration

- Package model + preprocessing + graph-context contract.
- Deploy a temporary endpoint.
- Connect API Gateway/Lambda or the documented application hosting path.
- Verify transaction scoring and graph evidence.
- Capture latency and operational metrics.

**Exit gate:** an actual end-to-end cloud request succeeds; endpoint is then deleted unless user explicitly approves keeping it active.

### Phase 13 — CI/CD, governance, final validation and teardown

- Add GitHub Actions tests and Docker build.
- Configure OIDC if cloud deployment automation is enabled.
- Add Terraform plan/manual approval workflow.
- Complete security and model documentation.
- Run end-to-end acceptance tests.
- Export artifacts and evidence.
- Destroy temporary AWS infrastructure and verify remaining resources.

**Exit gate:** reproducible repository, final reports, deployment evidence and verified AWS cleanup.

## 19. Instructions to the Local Coding Assistant (Qwen)

You are acting as a senior ML engineer, graph-learning engineer and pragmatic software architect. Follow these rules:

1. **Read this whole document before coding.** Treat it as project context, not a prompt to generate every file at once.
2. **Inspect before modifying.** First list the repository files, inspect the existing starter/data archives and read current source/tests. Do not assume a path or overwrite work without inspecting it.
3. **Work one milestone at a time.** Start with Phase 0/Phase 1 only unless the user explicitly asks for another phase.
4. **Give a short implementation plan first.** Then make focused changes to complete one small deliverable.
5. **Return complete files, not vague patches.** When changing a file, show its full final contents or provide the exact file written. Keep the project runnable.
6. **Use Windows PowerShell commands by default.** Include commands to create/activate the virtual environment, install dependencies, run scripts and run tests.
7. **Use Python 3.11 unless the user explicitly changes it.** Check compatibility before pinning package versions. Do not blindly install a CUDA wheel; verify the user's driver/PyTorch/CUDA environment first.
8. **Do not invent APIs, package options or AWS resources.** Check installed package versions and official documentation when a version-specific detail matters.
9. **Keep business logic out of notebooks.** Notebooks are for exploration; reusable logic belongs in `src/graphshield/` and scripts.
10. **Use typing, docstrings, structured logging, deterministic seeds, configuration files and clear exceptions.** Avoid giant monolithic scripts.
11. **Add tests with every meaningful feature.** Include negative cases and temporal leakage tests, not only happy paths.
12. **Never leak target labels.** Keep fraud labels/scenario metadata separate and enforce allowed model feature columns.
13. **Never use future graph information.** All historical aggregates and neighbourhoods must be point-in-time correct.
14. **Do not fabricate metrics or say tests passed unless you actually ran them.** Show exact test command and result. When unable to run a test, say so.
15. **Do not claim cloud deployment before it exists.** Distinguish local simulation, AWS plan, AWS deployment and a verified live request.
16. **Do not provision paid AWS services without explicit user approval.** Writing Terraform is allowed; running `terraform apply` or creating resources requires approval.
17. **Do not commit secrets or real personal/customer data.** Use `.env.example`, IAM roles, OIDC and synthetic data.
18. **Keep costs visible.** Before any AWS change, state the resources, region, expected runtime and pricing assumptions. Never promise that budget alerts hard-stop billing.
19. **Do not over-engineer the MVP.** Avoid Neptune, Kinesis, NAT Gateway, always-on endpoints and extra managed services until a clear requirement exists.
20. **Update docs and this roadmap's milestone status.** Record decisions and limitations. Add Architecture Decision Records when a meaningful trade-off is made.
21. **Ask only when blocked by an essential ambiguity.** Otherwise use the defaults in this document and state assumptions.
22. **At the end of each response, state:** files created/changed, commands to run, tests actually executed, known issues, and the next smallest milestone.

### First task for Qwen

Start by:

1. Listing the current project directory and identifying whether the main repository structure already exists.
2. Locating the downloaded `graphshield_synthetic_data_starter.zip` and `graphshield_synthetic_dataset_100k.zip` if present; do not assume their path.
3. Inspecting the starter README, generator, config, tests and dataset manifest.
4. Comparing the starter implementation with this specification and identifying gaps.
5. Proposing a safe migration plan into `src/graphshield/data/` and `scripts/` without losing the existing working implementation.
6. Implementing only that migration plus data-validation tests for Phase 1.

Do not begin GNN training or AWS provisioning until data validation and point-in-time graph design have passed their acceptance gates.

---

## 20. Current Project Status

At the time this context file was written:

- Product direction and high-level architecture are defined.
- A first synthetic data generator starter exists as a separate archive.
- A 100,000-transaction synthetic dataset archive exists.
- The full professional repository layout has been proposed, but migration into the main repository may not yet be complete.
- No GNN model has been established as the winning model.
- No final model metrics have been validated.
- No AWS resources should be assumed to have been provisioned.
- No live AWS deployment should be claimed.

**Next action:** inspect and integrate the existing synthetic data generator into the main `GraphShield-AI` repository, validate its outputs, and document any discovered defects before proceeding to graph construction.

