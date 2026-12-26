# Development Lifecycle & CI/CD Policy

How a change travels from idea to production-like deployment in GraphShield AI.

## Lifecycle overview

```
idea/issue → branch → local checks → PR → CI (lint/types/tests) → review → merge to main
   → CI on main (integration) → tagged release → (cloud phases only) plan → manual approval → deploy → verify → teardown
```

## Stage definitions

| Stage | Trigger | Gate |
|---|---|---|
| Local | developer machine | `ruff check`, `ruff format --check`, `mypy`, `pytest` (pre-commit runs first three automatically) |
| PR CI | pull request | same as local + coverage artifact; must be green to merge |
| Main CI | merge to `main` | adds integration tests |
| Release | git tag `vX.Y.Z` | changelog entry, model metadata recorded if model-affecting |
| Cloud deploy (Phase 9+) | manual `workflow_dispatch` | GitHub environment approval; **terraform plan shown, apply only by explicit human decision** |

## AWS spend policy (binding for this project)

- No `terraform apply` in automation, ever — plans yes, applies require the
  project owner's explicit approval outside CI.
- Authentication via GitHub OIDC → IAM role; no long-lived access keys in repo
  secrets.
- Budget envelope ≈ USD 200 credits (verify balance/type/expiry in billing
  console before Phase 9); keep USD 60–80 unallocated.
- Every cloud test window ends with the cleanup runbook (project brief §13.7).

## Environments

| Environment | Where | Lifetime |
|---|---|---|
| `local` | dev machine | persistent |
| `dev` (cloud) | AWS ap-south-1, Terraform-managed | ephemeral, torn down after each test window |

## Incident/defect flow

Bug → failing test first (red) → fix (green) → PR referencing the issue.
Data/leakage bugs additionally require a regression test in the leakage suite
and a note in `docs/`.

## What is intentionally NOT automated

- Deployment of paid infrastructure (see above).
- Model promotion to "approved": requires human review of the evaluation
  report against validation criteria.