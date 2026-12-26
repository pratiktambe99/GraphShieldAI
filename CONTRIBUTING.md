# Contributing & Engineering Lifecycle

This document defines how changes flow through this repository. It is the
day-to-day operating agreement; the phase roadmap lives in
`GRAPHSHIELD_PROJECT_CONTEXT.md`.

## 1. Branching model

| Branch | Purpose | Protection |
|---|---|---|
| `main` | Always releasable; every commit passed CI | Protected: PR + CI green + review required |
| `feat/<topic>` | New features / phases | Short-lived, merged via PR |
| `fix/<topic>` | Bug fixes | Short-lived, merged via PR |
| `docs/<topic>` | Documentation only | May merge with self-review |

Branch from `main`, keep PRs small (< ~400 diff lines where possible), delete
after merge.

## 2. Commit conventions (Conventional Commits)

Format: `type(scope): imperative summary` — body explains **why**.

Types: `feat`, `fix`, `test`, `docs`, `refactor`, `chore`, `ci`, `perf`.

Examples:
- `feat(data): add referential-integrity checks to validator`
- `test(graph): prove future transactions do not affect earlier features`
- `ci: add ruff format check to pipeline`

## 3. Definition of Done (per change)

1. Code with type hints and Google-style docstrings.
2. Tests added/updated, including negative and (for data/graph code)
   temporal-leakage cases.
3. `ruff check`, `ruff format --check`, `mypy`, `pytest` all pass locally.
4. No secrets, no datasets, no model artifacts committed.
5. Docs updated if behavior, schema, or config changed.
6. For milestone work: reproduce commands + actual test output recorded in
   `docs/`.

## 4. Quality gates (enforced by CI, see `.github/workflows/ci.yml`)

- PR: lint, format, strict mypy, unit tests + coverage.
- `main`: adds integration tests.
- Deploy: **manual approval via GitHub environment; Terraform plan only —
  `apply` is never automated in this project.**

## 5. Versioning & releases

- Semantic versioning `MAJOR.MINOR.PATCH` from `pyproject.toml`.
- A release = a git tag `vX.Y.Z` on `main` with a short changelog entry in
  `CHANGELOG.md` (added at first real release).
- Model releases additionally record: dataset version/hash, git SHA, config,
  metrics, and threshold — see §Model Registry plan in the project brief.

## 6. Architecture decisions

Meaningful trade-offs are captured as ADRs in `docs/architecture/`
(numbered, immutable once accepted; supersede rather than edit).

## 7. Security & data rules

- Synthetic data only. No real customer data, no secrets in the repo.
- `.env` is git-ignored; use `.env.example` as the template.
- AWS credentials via OIDC/IAM roles only (cloud phase).