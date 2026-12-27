# GraphShield AI

Graph-based financial transaction **fraud detection** proof of concept:
customers, accounts, transactions, devices and merchants are modelled as a
**heterogeneous temporal graph** and scored with GraphSAGE / R-GCN, fairly
compared against XGBoost and MLP baselines under **strict temporal leakage
prevention**.

> **Scope honesty:** experimental PoC on synthetic data. Not a validated
> banking product; no real-world fraud-prevalence claims.

## Status

| Phase | Milestone | Status |
|---|---|---|
| 0 | Repository & environment | **complete** |
| 1 | Synthetic data generator integration | **complete** (100k rows, seed 42, reproducible; 30/30 data-quality checks — see [report](docs/data_quality/data_quality_report.md)) |
| 2 | Exploratory analysis & graph schema | **complete** (typed schema contract, 0 integrity violations; EDA report + scenario subgraphs — see [analysis](docs/analysis/)) |
| 3 | Temporal graph construction | **complete** (PyG `HeteroData`, point-in-time snapshots, leakage + determinism tests; GPU-ready CUDA torch) |
| 4 | Feature engineering | **complete** (31-feature point-in-time matrix, train-only encoders, leakage-audit + truncation-invariance tests; see [feature dictionary](docs/features/feature_dictionary.md)) |
| 5 | Baselines | **complete** (rules + XGBoost + MLP, validation-frozen thresholds, test evaluated once; PR-AUC ≈ 0.77–0.78, shared-device blind spot documented — see [report](docs/reports/baselines.md)) |
| 6 | GNNs | **complete** (heterogeneous GraphSAGE + R-GCN + device-edge ablation on leakage-safe snapshots; test PR-AUC 0.98 vs 0.94 vs 0.86, shared-device recall 0.73 → 0.08 without device edges — see [report](docs/reports/gnns.md)) |
| 7 | Investigation layer | **complete** (rule-based evidence with anti-fabrication guarantees, bounded neighbourhoods, ranked paths, frozen-threshold alerts + review workflow; 122 validation alerts, 115 fraud — see [report](docs/reports/investigation.md)) |
| 8 | App | **complete** (FastAPI scoring/alerts API + React dashboard with investigation workflow; local end-to-end verified) |
| 9–13 | AWS, MLOps, CI/CD hardening, teardown | pending |

Full roadmap and engineering rules: [`GRAPHSHIELD_PROJECT_CONTEXT.md`](GRAPHSHIELD_PROJECT_CONTEXT.md).

## Quick start (Windows / PowerShell)

```powershell
# 1. Bootstrap (creates .venv with Python 3.11, installs deps + hooks)
pwsh -File scripts\bootstrap.ps1

# 2. Activate
.\.venv\Scripts\Activate.ps1

# 3. Quality checks
ruff check .
ruff format --check .
mypy
pytest

# 4. Generate + validate the synthetic dataset (Phase 1)
python scripts\generate_data.py --config configs\dev.json --output data\generated
python scripts\run_data_quality.py --dataset data\generated

# 5. Exploratory analysis, schema integrity check, subgraph visualisations (Phase 2)
python scripts\run_eda.py --dataset data\generated

# 6. One-time: install the graph extra (NVIDIA GPU: use the cu128 wheel index)
#    pip install -e ".[graph]" --index-url https://download.pytorch.org/whl/cu128

# 7. Build the temporal graph artifacts (Phase 3)
python scripts\build_graph.py --dataset data\generated --config configs\dev.json

# 8. Build the point-in-time feature matrices + feature dictionary (Phase 4)
python scripts\build_features.py --dataset data\generated --output artifacts

# 9. One-time: install the ML extra (baselines: XGBoost + scikit-learn)
#    pip install -e ".[ml]"

# 10. Run the baseline experiment (Phase 5)
python scripts\run_baselines.py --dataset data\generated

# 11. Run the GNN comparison (Phase 6; needs the graph extra from step 6)
python scripts\run_gnns.py --dataset data\generated

# 12. Generate alerts + investigation evidence (Phase 7; reuses Phase 6 model)
python scripts\run_investigation.py --dataset data\generated

# 13. Start the API server (Phase 8; pre-scores all splits at startup, ~30s)
uvicorn app.backend.main:app --port 8000

# 14. Start the dashboard in a second terminal (proxies API calls to :8000)
cd app\frontend
npm install
npm run dev
# open http://localhost:5173
```

## Application (Phase 8)

The PoC ships a small end-to-end app: a FastAPI backend that serves the
trained model, and a React + TypeScript + Tailwind dashboard.

- **API** (`app/backend/`): `GET /health`, `POST /transactions/score`,
  `GET /transactions/{id}`, `GET /transactions/{id}/graph`, `GET /alerts`,
  `PUT /alerts/{id}/review`, `GET /models`, `GET /metrics`. Scoring never
  accepts caller-supplied labels; errors return a clean
  `{"error", "detail"}` envelope without stack traces or secrets. Interactive
  docs at `http://localhost:8000/docs`.
- **Dashboard** (`app/frontend/`): Overview, transaction scoring with grounded
  evidence cards, graph explorer (bounded point-in-time neighbourhoods),
  investigation centre with the review workflow
  (`NEW → IN_REVIEW → CLEARED | CONFIRMED_FRAUD`), and model monitoring.
  Every value comes from the API — nothing is hardcoded.
- **Config**: backend paths/behaviour via `GRAPHSHEILD_*` environment
  variables (see `app/backend/config.py`).

### Running with Docker

```powershell
docker compose -f docker\docker-compose.yml up --build
# dashboard: http://localhost:5173 · API: http://localhost:8000
```

Requires Docker Desktop and the dataset/artifacts already generated on disk
(they are mounted into the backend container). The images have not been
exercised in CI.

## Engineering standards

- **CI/CD:** GitHub Actions — lint/types/tests on every PR, integration on
  `main`, deployment is manual and approval-gated (see
  [docs/development/lifecycle.md](docs/development/lifecycle.md) and
  [ADR-0002](docs/architecture/ADR-0002-ci-cd-strategy.md)).
- **Contribution rules:** [CONTRIBUTING.md](CONTRIBUTING.md) — conventional
  commits, small PRs, Definition of Done.
- **Decisions:** Architecture Decision Records in `docs/architecture/`.

## Repository layout

```
configs/        # generation & model configuration (no hardcoded values in code)
app/
    backend/    # FastAPI app factory, routes, schemas, alert feed (Phase 8)
    frontend/   # React + Vite dashboard (Phase 8)
data/           # raw/processed/splits — ignored by Git
docker/         # Dockerfiles, nginx config, docker-compose (Phase 8)
docs/           # architecture, development lifecycle, future reports
scripts/        # developer entry points
src/graphshield/
    common/     # logging, shared utilities
    analysis/   # EDA profiling, subgraph visualisation (Phase 2)
    data/       # generator, validator, loader (Phase 1)
    graph/      # schema, temporal graph construction (Phase 3)
    features/   # point-in-time feature engineering (Phase 4)
    models/     # baselines, graphsage, rgcn (Phases 5–6)
    training/ evaluation/ investigation/ inference/
tests/          # unit / integration / graph / models / api
.github/workflows/  # ci.yml, deploy.yml
```

## Data & security

Synthetic data only. Secrets and datasets never enter Git (`.env.example` is
the template; `data/` subfolders are ignored). AWS work uses OIDC and
human-approved, plan-only Terraform.