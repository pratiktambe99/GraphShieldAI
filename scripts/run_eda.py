"""Run Phase 2 exploratory analysis over a generated dataset.

Usage (from the repository root):
    python scripts/run_eda.py --dataset data/generated

Writes (committed evidence for the Phase 2 exit gate):
    docs/analysis/eda_report.md          — distributions, fraud signatures, counts
    docs/analysis/graph_schema.md        — generated from the schema contract
    docs/analysis/subgraphs/*.svg        — sample fraud subgraphs for review
"""

from __future__ import annotations

import argparse
from pathlib import Path

from graphshield.analysis.profiling import render_markdown, run_eda
from graphshield.analysis.subgraphs import render_explorer_html, render_scenario_subgraphs
from graphshield.common.logging import configure_logging
from graphshield.graph.schema import NODE_TYPES, RELATION_TYPES, validate_against_dataset


def render_schema_markdown(violations: list[str]) -> str:
    """Render the declared graph schema as a Markdown contract document."""
    lines = [
        "# Graph schema — GraphShield AI",
        "",
        "> Machine-generated from `src/graphshield/graph/schema.py` — the single",
        "> source of truth for Phase 3 graph construction. Do not edit by hand.",
        "",
        "## Node types",
        "",
        "| Type | Key column | Source file |",
        "|---|---|---|",
    ]
    for node in NODE_TYPES.values():
        lines.append(f"| `{node.name}` | `{node.id_column}` | `{node.source_file}` |")
    lines += [
        "",
        "## Relation types",
        "",
        "| Relation | Source → Target | Timestamped |",
        "|---|---|---|",
    ]
    for rel in RELATION_TYPES.values():
        ts = "yes (point-in-time filtering required)" if rel.timestamped else "no (static)"
        lines.append(f"| `{rel.name}` | {rel.source_type} → {rel.target_type} | {ts} |")
    lines += [
        "| `USES_DEVICE` (historical) | account → device | yes (first-seen time) |",
        "",
        "## Integrity check",
        "",
        f"Referential-integrity validation against the dataset: "
        f"{'✅ PASSED (0 violations)' if not violations else '❌ FAILED'}",
    ]
    for v in violations:
        lines.append(f"- {v}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Phase 2 EDA + graph schema review artifacts.")
    parser.add_argument("--dataset", default="data/generated", help="Dataset directory.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    configure_logging(level=args.log_level)
    root = Path(__file__).resolve().parent.parent
    analysis_dir = root / "docs" / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    profile = run_eda(args.dataset)
    (analysis_dir / "eda_report.md").write_text(render_markdown(profile), encoding="utf-8")

    violations = validate_against_dataset(args.dataset)
    (analysis_dir / "graph_schema.md").write_text(render_schema_markdown(violations), encoding="utf-8")

    svgs = render_scenario_subgraphs(args.dataset, analysis_dir / "subgraphs")
    explorer = render_explorer_html(svgs, analysis_dir / "subgraph_explorer.html")

    print(f"EDA report:      {analysis_dir / 'eda_report.md'}")
    print(f"Schema doc:      {analysis_dir / 'graph_schema.md'}")
    for svg in svgs:
        print(f"Subgraph:        {svg}")
    print(f"Explorer page:   {explorer}")
    if violations:
        for v in violations:
            print(f"SCHEMA VIOLATION: {v}")
        raise SystemExit(1)
    print("Schema integrity: PASSED (0 violations)")


if __name__ == "__main__":
    main()
