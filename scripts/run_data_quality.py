"""Validate a generated dataset and write a data-quality report.

Usage (from the repository root):
    python scripts/run_data_quality.py --dataset data/generated

Writes:
    artifacts/data_quality_report.json   (machine-readable, git-ignored)
    docs/data_quality/data_quality_report.md  (human-readable evidence, committed)
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from graphshield.common.logging import configure_logging
from graphshield.data.validator import ValidationResult, validate_dataset


def render_markdown(result: ValidationResult, generated_at: str) -> str:
    """Render a validation result as a Markdown report."""
    lines = [
        "# Data Quality Report — GraphShield AI (Phase 1)",
        "",
        f"- **Dataset:** `{result.dataset_dir}`",
        f"- **Generated:** {generated_at}",
        f"- **Overall:** {'✅ PASSED' if result.passed else '❌ FAILED'} "
        f"({sum(c.passed for c in result.checks)}/{len(result.checks)} checks)",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for check in result.checks:
        mark = "✅" if check.passed else "❌"
        lines.append(f"| `{check.name}` | {mark} | {check.detail} |")
    stats = result.stats
    time_range = stats.get("time_range", ["?", "?"])
    lines += [
        "",
        "## Statistics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Rows | {stats.get('rows', {})} |",
        f"| Fraud prevalence (actual) | {stats.get('fraud_prevalence_actual')} |",
        f"| Split distribution | {stats.get('split_distribution', {})} |",
        f"| Amount range | {stats.get('amount_min')} – {stats.get('amount_max')} |",
        f"| Time range | {time_range[0]} → {time_range[1]} |",
        "",
        "## Null counts (transactions.csv)",
        "",
        "| Column | Nulls |",
        "|---|---|",
    ]
    for col, n in stats.get("null_counts", {}).items():
        lines.append(f"| `{col}` | {n} |")
    lines += [
        "",
        "> Synthetic data only. This report is machine-generated; re-run",
        "> `python scripts/run_data_quality.py` to reproduce.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Validate a generated dataset and write a quality report.")
    parser.add_argument("--dataset", default="data/generated", help="Dataset directory to validate.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    configure_logging(level=args.log_level)
    result = validate_dataset(args.dataset)

    root = Path(__file__).resolve().parent.parent
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "data_quality_report.json").write_text(
        json.dumps(
            {
                "dataset_dir": result.dataset_dir,
                "passed": result.passed,
                "checks": [c.__dict__ for c in result.checks],
                "stats": result.stats,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    md_dir = root / "docs" / "data_quality"
    md_dir.mkdir(parents=True, exist_ok=True)
    (md_dir / "data_quality_report.md").write_text(render_markdown(result, generated_at), encoding="utf-8")

    print(
        f"Overall: {'PASSED' if result.passed else 'FAILED'} "
        f"({sum(c.passed for c in result.checks)}/{len(result.checks)} checks)"
    )
    for check in result.failures:
        print(f"  FAILED: {check.name}: {check.detail}")
    print(f"Report: {md_dir / 'data_quality_report.md'}")
    raise SystemExit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
