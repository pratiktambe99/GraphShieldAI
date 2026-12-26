"""Build per-split feature matrices and persist artifacts.

Flow:
1. Assemble the unencoded feature frame (point-in-time engine).
2. Fit categorical encoders on the training split only (brief §251).
3. Validate every split matrix against the feature contract; abort on any
   forbidden/undeclared column.
4. Persist matrices to ``artifacts/features/`` and the fitted encoder to
   ``artifacts/preprocessing/`` with a hash manifest.
5. Render ``docs/features/feature_dictionary.md`` from the contract module.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from graphshield.common.logging import configure_logging
from graphshield.features import (
    build_raw_feature_frame,
    fit_and_encode,
    load_splits,
    render_dictionary_markdown,
    save_feature_artifacts,
    validate_matrices,
)


def main(argv: list[str] | None = None) -> int:
    """Build, validate and persist the per-split feature matrices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--docs", type=Path, default=Path("docs/features"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    configure_logging(args.log_level)

    print(f"Assembling raw feature frame from {args.dataset}")
    frame = build_raw_feature_frame(args.dataset)
    splits = load_splits(args.dataset)
    print(f"Feature frame: {len(frame)} transactions x {frame.shape[1]} columns")

    matrices, encoder = fit_and_encode(frame, splits)
    violations = validate_matrices(matrices)
    if violations:
        for violation in violations:
            print(f"CONTRACT VIOLATION: {violation}")
        return 1
    for split_name, matrix in sorted(matrices.items()):
        print(f"Split {split_name}: {len(matrix)} rows x {matrix.shape[1]} columns")

    manifest_path = save_feature_artifacts(args.output, matrices, encoder)
    print(f"Manifest written: {manifest_path}")

    docs_dir: Path = args.docs
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs_path = docs_dir / "feature_dictionary.md"
    docs_path.write_text(render_dictionary_markdown(), encoding="utf-8")
    print(f"Feature dictionary rendered: {docs_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
