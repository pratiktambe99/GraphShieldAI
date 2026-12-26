# ADR-0002: CI/CD strategy — automated quality, human-gated deployment

- **Status:** Accepted
- **Date:** 2026-12-26
- **Deciders:** project owner + coding assistant

## Context

The brief (§14.3, §13.6) requires CI/CD but forbids automated provisioning of
paid AWS resources and prefers OIDC over long-lived keys. Budget is a ~USD 200
credit envelope that must not be spent automatically.

## Decision

1. **CI (`ci.yml`)** — on every PR and push to `main`: ruff lint, ruff format
   check, strict mypy, unit tests with coverage. On `main` only: integration
   tests. Fail-fast ordering (lint → types → tests).
2. **CD (`deploy.yml`)** — deliberately minimal: manual `workflow_dispatch`,
   bound to the GitHub `production` environment (required reviewers), and
   currently a no-op placeholder until Phase 9 Terraform exists. It will run
   `terraform plan` only; `apply` is never part of automation.
3. **Pre-commit hooks** mirror the CI checks so feedback happens before
   commits, not after failed pushes.
4. **No auto-deploy triggers** (no deploy-on-tag, no schedule) while the AWS
   phase is pending.

## Consequences

- Pushes cannot break `main` silently; deploy risk is human-mediated.
- Reviewers must configure branch protection + environment reviewers on
  GitHub (documented in `docs/development/lifecycle.md`); CI files alone do
  not enforce them.
- Adding real Terraform later means extending `deploy.yml`, not redesigning
  the approval model.