"""Deterministic subgraph rendering for manual review (Phase 2).

Renders small neighbourhoods around fraud transactions as standalone SVG
files — no plotting dependencies, fully deterministic output, reviewable in
any browser or image viewer. Fraud-tainted nodes are highlighted so the
scenario structure is visible at a glance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_NODE_COLORS = {
    "transaction": "#c0392b",
    "account": "#2980b9",
    "device": "#27ae60",
    "merchant": "#8e44ad",
    "customer": "#7f8c8d",
}

_SHAPE_RADIUS = {"transaction": 14, "account": 11, "device": 9, "merchant": 10, "customer": 8}


@dataclass(frozen=True)
class SubgraphSpec:
    """One rendered subgraph: seed transactions plus their 1-hop neighbourhood."""

    name: str
    seed_transaction_ids: list[str]


def collect_neighbourhood(
    edges: pd.DataFrame, seed_tx_ids: list[str]
) -> tuple[set[tuple[str, str]], list[tuple[str, str, str, str]]]:
    """Collect nodes and edges within one hop of the seed transactions.

    Returns:
        (nodes, edges) where nodes are ``(type, id)`` pairs and edges are
        ``(source_type, source_id, relation, target_id_target)`` tuples.
    """
    nodes: set[tuple[str, str]] = set()
    out_edges: list[tuple[str, str, str, str]] = []
    seeds = set(seed_tx_ids)
    relevant = edges[edges["source_id"].isin(seeds) | edges["target_id"].isin(seeds)]
    for _, row in relevant.iterrows():
        src = (str(row["source_type"]), str(row["source_id"]))
        tgt = (str(row["target_type"]), str(row["target_id"]))
        nodes.add(src)
        nodes.add(tgt)
        out_edges.append((src[0], src[1], str(row["relation"]), tgt[1]))
    return nodes, out_edges


def render_svg(nodes: set[tuple[str, str]], edges: list[tuple[str, str, str, str]], title: str) -> str:
    """Render a node/edge set as a radial-layout SVG string.

    Seed transactions sit at the centre; every other node is placed on a
    concentric ring by node type. Deterministic: same input → same output.
    """
    seeds = {nid for ntype, nid in nodes if ntype == "transaction"}
    width, height = 900, 700
    cx, cy = width / 2, height / 2 + 20

    positions: dict[tuple[str, str], tuple[float, float]] = {}
    for nid in seeds:
        positions[("transaction", nid)] = (cx, cy)

    ring_types = ["account", "device", "merchant", "customer"]
    for ring_index, ntype in enumerate(ring_types):
        ring = sorted((nid for t, nid in nodes if t == ntype and (ntype, nid) not in positions))
        radius = 130 + ring_index * 120
        count = max(len(ring), 1)
        for i, nid in enumerate(ring):
            angle = 2 * math.pi * i / count - math.pi / 2
            positions[(ntype, nid)] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#fdfdfd"/>',
        f'<text x="{cx}" y="30" text-anchor="middle" font-size="18" font-weight="bold">{title}</text>',
    ]
    for src_type, src_id, relation, tgt_id in edges:
        src = positions.get((src_type, src_id)) or positions.get(("transaction", src_id))
        tgt = positions.get(("transaction", tgt_id))
        if src is None or tgt is None:
            continue
        lines.append(
            f'<line x1="{src[0]:.1f}" y1="{src[1]:.1f}" x2="{tgt[0]:.1f}" y2="{tgt[1]:.1f}" '
            f'stroke="#bbb" stroke-width="1.2"/>'
        )
        mid = ((src[0] + tgt[0]) / 2, (src[1] + tgt[1]) / 2)
        lines.append(
            f'<text x="{mid[0]:.1f}" y="{mid[1]:.1f}" font-size="8" fill="#666" '
            f'text-anchor="middle">{relation}</text>'
        )
    for (ntype, nid), (x, y) in sorted(positions.items()):
        r = _SHAPE_RADIUS.get(ntype, 9)
        colour = _NODE_COLORS.get(ntype, "#333")
        label = (
            nid.replace("ACC_", "A:")
            .replace("DEV_", "D:")
            .replace("MER_", "M:")
            .replace("CUST_", "C:")
            .replace("TXN_", "T:")
        )
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{colour}" opacity="0.85"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{y + r + 11:.1f}" font-size="8" text-anchor="middle" '
            f'fill="#333">{label}</text>'
        )
    legend_y = height - 40
    for i, (ntype, colour) in enumerate(_NODE_COLORS.items()):
        x = 40 + i * 170
        lines.append(f'<circle cx="{x}" cy="{legend_y}" r="7" fill="{colour}"/>')
        lines.append(f'<text x="{x + 12}" y="{legend_y + 4}" font-size="11" fill="#333">{ntype}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_explorer_html(svg_paths: list[Path], output_path: Path) -> Path:
    """Bundle rendered SVGs into a single self-contained interactive HTML page.

    No external dependencies or network access: the page inlines each SVG and
    switches between fraud scenarios with plain JavaScript, so it opens from
    disk in any browser and is safe to commit.
    """
    if not svg_paths:
        raise ValueError("no subgraph SVGs to bundle")
    tabs: list[str] = []
    panels: list[str] = []
    for i, path in enumerate(svg_paths):
        scenario = path.stem.removeprefix("subgraph_")
        svg = path.read_text(encoding="utf-8").strip()
        active = " active" if i == 0 else ""
        tabs.append(f'<button class="tab{active}" onclick="show({i})">{scenario}</button>')
        panels.append(f'<div class="panel{active}" id="panel-{i}">{svg}</div>')
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GraphShield AI — fraud subgraph explorer</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 0; background: #f4f6f8; color: #222; }}
  header {{ padding: 16px 24px; background: #1b2a41; color: #fff; }}
  header h1 {{ margin: 0; font-size: 20px; }}
  header p {{ margin: 4px 0 0; font-size: 13px; color: #c9d6e3; }}
  nav {{ padding: 12px 24px; background: #fff; border-bottom: 1px solid #ddd; }}
  .tab {{ margin-right: 8px; padding: 6px 14px; border: 1px solid #bbb; border-radius: 16px;
         background: #eee; cursor: pointer; font-size: 13px; }}
  .tab.active {{ background: #1b2a41; color: #fff; border-color: #1b2a41; }}
  .panel {{ display: none; padding: 16px 24px; }}
  .panel.active {{ display: block; }}
  .panel svg {{ max-width: 100%; height: auto; background: #fdfdfd;
               border: 1px solid #ddd; border-radius: 6px; }}
</style>
</head>
<body>
<header>
  <h1>GraphShield AI — fraud subgraph explorer</h1>
  <p>One-hop neighbourhoods around seed fraud transactions, per scenario. Generated
     deterministically by ``scripts/run_eda.py``.</p>
</header>
<nav>{"".join(tabs)}</nav>
{"".join(panels)}
<script>
function show(i) {{
  document.querySelectorAll(".panel").forEach((p, j) =>
    p.classList.toggle("active", i === j));
  document.querySelectorAll(".tab").forEach((t, j) =>
    t.classList.toggle("active", i === j));
}}
</script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path


def render_scenario_subgraphs(
    dataset_dir: str | Path, output_dir: str | Path, max_nodes: int = 40
) -> list[Path]:
    """Render one SVG per fraud scenario around its first fraud transactions.

    Only the smallest representative neighbourhoods are rendered (capped at
    ``max_nodes``) so the images stay readable for manual review.

    Returns:
        Paths of the written SVG files.
    """
    root = Path(dataset_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    edges = pd.read_csv(root / "processed" / "edges.csv")
    gt = pd.read_csv(root / "labels" / "fraud_scenario_ground_truth.csv")

    written: list[Path] = []
    for scenario in sorted(gt["fraud_scenario"].unique()):
        scenario_tx = gt.loc[gt["fraud_scenario"] == scenario, "transaction_id"].astype(str)
        # Pick seeds whose neighbourhoods are small enough to stay readable.
        seeds: list[str] = []
        for tx_id in scenario_tx.tolist():
            nodes, cand_edges = collect_neighbourhood(edges, [tx_id])
            if len(nodes) <= max_nodes:
                seeds.append(tx_id)
            if len(seeds) >= 3:
                break
        if not seeds:
            seeds = scenario_tx.tolist()[:1]
        nodes, sub_edges = collect_neighbourhood(edges, seeds)
        svg = render_svg(nodes, sub_edges, f"Fraud subgraph — {scenario} (seeds: {', '.join(seeds)})")
        path = out / f"subgraph_{scenario}.svg"
        path.write_text(svg, encoding="utf-8")
        written.append(path)
    return written
