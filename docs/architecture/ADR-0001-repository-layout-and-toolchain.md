# ADR-0001: Repository layout and quality toolchain

- **Status:** Accepted
- **Date:** 2026-12-26
- **Deciders:** project owner + coding assistant

## Context

The project must be corporate-grade: reproducible, typed, tested, and honest
about evidence. A starter synthetic-data generator exists as a separate
archive and must eventually be migrated into the main repository.

## Decision

1. **`src/` package layout** (`src/graphshield/`) per the project brief §12,
   installed editable (`pip install -e ".[dev]"`). Prevents accidental
   imports of the working directory instead of the installed package.
2. **Python 3.11** as the single supported version (matches brief rule 7).
3. **Toolchain:** ruff (lint + format), mypy in `strict` mode, pytest with
   coverage, pre-commit hooks mirroring CI. Enforced identically locally and
   in GitHub Actions so "passes locally" and "passes CI" mean the same thing.
4. **Data and artifacts stay out of Git** (`data/raw|processed|splits/`,
   `artifacts/`, model weights, Terraform state).
5. Starter generator will be migrated into `src/graphshield/data/` in
   Phase 1 rather than kept as a sibling package.

## Consequences

- Stricter onboarding (must run bootstrap script), but every commit is
  machine-checked.
- `strict` mypy may require `# type: ignore` discipline early; accepted cost.
- Large datasets require an out-of-band distribution story (documented in
  `data/README.md`).