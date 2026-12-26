"""Build and persist the Phase 3 temporal graph artifacts.

Usage (from the repository root):
    python scripts/build_graph.py --dataset data/generated --config configs/dev.json

Writes (under artifacts/, gitignored):
    artifacts/graph/full/          — the complete graph (no cutoff)
    artifacts/graph/train_window/  — point-in-time snapshot at the train/split boundary

The point-in-time snapshot is the graph Phase 4 feature engineering must use
for training rows: nothing observed after the cutoff can leak into features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from graphshield.common.logging import configure_logging
from graphshield.data.config import load_config
from graphshield.graph.builder import build_graph


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Phase 3 temporal graph construction.")
    parser.add_argument("--dataset", default="data/generated", help="Dataset directory.")
    parser.add_argument("--config", default="configs/dev.json", help="Generation config (for split dates).")
    parser.add_argument("--output", default="artifacts/graph", help="Artifact output directory.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    configure_logging(level=args.log_level)
    config = load_config(args.config)

    out_root = Path(args.output)

    # Full graph — used for structural checks and investigation views.
    full = build_graph(args.dataset)
    full.save(out_root / "full")
    counts = {ntype: full.node_count(ntype) for ntype in sorted(full.mapping)}
    print(f"Full graph:         {out_root / 'full'}  nodes={counts}")

    # Point-in-time snapshot at the train/split boundary.
    start = str(config["start_date"])
    train_end_day = int(config["train_end_day"])
    cutoff = (pd.Timestamp(start) + pd.Timedelta(days=train_end_day)).isoformat()
    pit = build_graph(args.dataset, as_of=cutoff)
    pit.save(out_root / "train_window")
    pit_counts = {ntype: pit.node_count(ntype) for ntype in sorted(pit.mapping)}
    print(f"Train-window graph: {out_root / 'train_window'}  as_of={cutoff}  nodes={pit_counts}")

    summary = {
        "dataset": str(Path(args.dataset).resolve()),
        "full": {"node_counts": counts, "relations": sorted({r for _, r, _ in full.relation_stores()})},
        "train_window": {"as_of": cutoff, "node_counts": pit_counts},
    }
    (out_root / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary:            {out_root / 'build_summary.json'}")


if __name__ == "__main__":
    main()
