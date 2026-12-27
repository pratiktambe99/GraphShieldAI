"""Run the Phase 7 investigation layer end to end.

Flow (leakage discipline identical to Phase 6):

1. Load the frozen alerting threshold for the configured model from
   ``artifacts/models/gnn_metrics.json`` — thresholds are never re-selected
   here, so the operating point stays exactly what validation froze.
2. Build the point-in-time snapshot graph for the chosen split (default:
   **validation** — the test split was evaluated once in Phase 6 and stays
   untouched).
3. Score the split with the persisted Phase 6 model.
4. For every transaction at or above the frozen threshold, extract
   rule-based, fact-derived evidence and a bounded neighbourhood from the
   snapshot, and assemble an :class:`AlertRecord`.
5. Persist ``artifacts/alerts/alerts.json``, an empty
   ``artifacts/alerts/review_status.json`` workflow store, a reproducibility
   manifest, and render ``docs/reports/investigation.md``.

Example:
    python scripts/run_investigation.py --dataset data/generated
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graphshield.evaluation import attach_labels, label_array, load_ground_truth, scenario_array
from graphshield.features import FEATURE_COLUMNS, load_matrix
from graphshield.graph.builder import build_graph
from graphshield.investigation import (
    InvestigationContext,
    extract_evidence,
    make_alert,
    retrieve_neighbourhood,
    shared_device_partners,
    transfer_chain,
)
from graphshield.models.gnn import (
    GnnModel,
    build_bundle,
    fit_standardiser,
    score_bundle,
    snapshot_cutoffs,
)


def _git_commit() -> str:
    """Current git commit, or ``unknown`` outside a repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _file_sha256(path: Path) -> str:
    """Hash a file's contents for the reproducibility manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_device(requested: str) -> str:
    """Map ``auto`` to cuda when available."""
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_frozen_threshold(metrics_path: Path, model_name: str) -> float:
    """Read the Phase 6 frozen threshold; refuse to run without it."""
    if not metrics_path.exists():
        msg = f"missing {metrics_path} — run scripts/run_gnns.py (Phase 6) first"
        raise FileNotFoundError(msg)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    thresholds = metrics.get("thresholds", {})
    if model_name not in thresholds:
        msg = f"model {model_name!r} has no frozen threshold in {metrics_path}"
        raise KeyError(msg)
    return float(thresholds[model_name])


def _pick_walkthrough(alerts: list[dict[str, Any]], labels: dict[str, int]) -> list[dict[str, Any]]:
    """Choose up to three alerts to walk through in the report.

    Priority: a fraud alert with shared-device evidence, a fraud alert with
    another evidence type, then a false positive (scored but not fraud) —
    the last one demonstrates the review workflow clearing an alert.
    """
    picked: list[dict[str, Any]] = []
    used: set[str] = set()

    def is_fraud(alert: dict[str, Any]) -> bool:
        return labels.get(alert["transaction_id"], 0) == 1

    for alert in alerts:
        if alert["alert_id"] in used:
            continue
        if is_fraud(alert) and any(e["evidence_type"] == "shared_device" for e in alert["evidence"]):
            picked.append(alert)
            used.add(alert["alert_id"])
            break
    for alert in alerts:
        if alert["alert_id"] in used:
            continue
        if is_fraud(alert) and alert["evidence"]:
            picked.append(alert)
            used.add(alert["alert_id"])
            break
    for alert in alerts:
        if alert["alert_id"] in used:
            continue
        if not is_fraud(alert):
            picked.append(alert)
            used.add(alert["alert_id"])
            break
    return picked


def _render_alert_section(alert: dict[str, Any], labels: dict[str, int], ctx_label: str) -> list[str]:
    """Markdown walkthrough of one alert: verdict, evidence, neighbourhood."""
    fraud = labels.get(alert["transaction_id"], 0) == 1
    lines = [
        f"### {ctx_label}: `{alert['transaction_id']}` (score {alert['fraud_score']:.4f})",
        "",
        f"Ground-truth label: **{'fraud' if fraud else 'legitimate'}** "
        "(used for reporting only — never visible to the model or the evidence rules).",
        "",
        f"Risk band **{alert['risk_category']}** against frozen threshold "
        f"{alert['threshold']:.4f}; requires investigation: "
        f"{str(alert['requires_investigation']).lower()}.",
        "",
        "**Evidence (fact-derived, with provenance):**",
        "",
    ]
    if alert["evidence"]:
        for item in alert["evidence"]:
            lines.append(f"- `{item['evidence_type']}` (severity {item['severity']}): {item['description']}")
            provenance = ", ".join(f"{p['node_type']}:{p['node_id']}" for p in item["provenance"])
            lines.append(f"  - provenance: {provenance}; observed_at: {item['observed_at']}")
    else:
        lines.append("- (no rule fired — the model flagged it on structure alone; a reviewer may clear it)")
    lines += [
        "",
        f"**Neighbourhood ({len(alert['neighbours'])} nodes, bounded):** "
        + ", ".join(f"{n['node_type']}:{n['node_id']}" for n in alert["neighbours"][:12])
        + (" ..." if len(alert["neighbours"]) > 12 else ""),
        "",
    ]
    return lines


def _evidence_frequency_rows(alerts: list[dict[str, Any]], labels: dict[str, int]) -> list[str]:
    """Markdown rows: evidence type -> alerts fired, fraud rate among them."""
    counts: dict[str, list[int]] = {}
    for alert in alerts:
        types = {item["evidence_type"] for item in alert["evidence"]}
        for evidence_type in types:
            counts.setdefault(evidence_type, []).append(labels.get(alert["transaction_id"], 0))
    lines = [
        "| Evidence type | Alerts with this evidence | Fraud share |",
        "|---|---|---|",
    ]
    for evidence_type in sorted(counts):
        values = counts[evidence_type]
        fraud_share = float(np.mean(values)) if values else 0.0
        lines.append(f"| {evidence_type} | {len(values)} | {fraud_share:.2%} |")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Score the split, build alerts with evidence, persist artifacts + report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/generated"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("configs/investigation.json"))
    parser.add_argument("--generation-config", type=Path, default=Path("configs/dev.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/reports/investigation.md"))
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)

    with args.config.open(encoding="utf-8") as handle:
        config: dict[str, Any] = json.load(handle)
    for section in ("seed", "model_name", "risk_bands", "neighbourhood", "evidence"):
        if section not in config:
            msg = f"investigation config missing section: {section}"
            raise ValueError(msg)
    with args.generation_config.open(encoding="utf-8") as handle:
        generation_config: dict[str, Any] = json.load(handle)

    model_name = str(config["model_name"])
    threshold = _load_frozen_threshold(args.artifacts / "models" / "gnn_metrics.json", model_name)
    medium_fraction = float(config["risk_bands"]["medium_fraction"])
    neighbourhood_cfg = config["neighbourhood"]
    evidence_cfg = config["evidence"]
    print(f"Model: {model_name} — frozen threshold {threshold:.4f} (Phase 6, validation)")

    device = _resolve_device(args.device)
    print(f"Device: {device}")

    cutoffs = snapshot_cutoffs(generation_config)
    cutoff = cutoffs[args.split]
    print(f"Building {args.split} snapshot (as_of={cutoff or 'full graph'}) ...")
    graph = build_graph(args.dataset, as_of=cutoff or None)

    train_frame = load_matrix(args.artifacts / "features", "train")
    standardiser = fit_standardiser(train_frame, FEATURE_COLUMNS)
    split_frame = load_matrix(args.artifacts / "features", args.split)
    ground_truth = load_ground_truth(args.dataset)
    split_frame = attach_labels(split_frame, ground_truth)
    y = label_array(split_frame)
    scenarios = scenario_array(split_frame)
    labels_by_tx = dict(zip(split_frame["transaction_id"].astype(str), y.astype(int), strict=True))

    bundle = build_bundle(
        args.split,
        graph,
        split_frame,
        FEATURE_COLUMNS,
        standardiser,
        y=y,
        scenarios=scenarios,
        data=graph.data,
    )
    model = GnnModel.load(args.artifacts / "models" / model_name)
    model.to(device)
    model.eval()
    with torch.no_grad():
        scores = score_bundle(model, bundle.to(device))
    print(f"Scored {len(scores)} {args.split} transactions")

    ctx = InvestigationContext(graph, args.dataset)
    created_at = datetime.now(UTC).isoformat()
    alerts: list[dict[str, Any]] = []
    for index in np.argsort(-scores, kind="stable"):
        score = float(scores[index])
        if score < threshold:
            break
        tx_id = str(bundle.transaction_ids[index])
        evidence = extract_evidence(ctx, tx_id, evidence_cfg)
        neighbours = retrieve_neighbourhood(
            ctx,
            tx_id,
            max_hops=int(neighbourhood_cfg["max_hops"]),
            max_nodes=int(neighbourhood_cfg["max_nodes"]),
            max_per_type=int(neighbourhood_cfg["max_per_type"]),
        )
        record = make_alert(
            transaction_id=tx_id,
            fraud_score=score,
            model_name=model_name,
            threshold=threshold,
            medium_fraction=medium_fraction,
            evidence=tuple(evidence),
            neighbours=tuple(neighbours),
            created_at=created_at,
        )
        alerts.append(record.to_json())
    print(f"Alerts at/above threshold: {len(alerts)}")

    # Persist alert store + review workflow + manifest.
    alerts_dir = args.artifacts / "alerts"
    alerts_dir.mkdir(parents=True, exist_ok=True)
    (alerts_dir / "alerts.json").write_text(
        json.dumps(
            {"model_name": model_name, "threshold": threshold, "split": args.split, "alerts": alerts},
            indent=2,
        ),
        encoding="utf-8",
    )
    review_path = alerts_dir / "review_status.json"
    if not review_path.exists():
        review_path.write_text("{}", encoding="utf-8")
    manifest = {
        "git_commit": _git_commit(),
        "config_path": str(args.config),
        "config_sha256": _file_sha256(args.config),
        "generation_config_sha256": _file_sha256(args.generation_config),
        "threshold_source": str(args.artifacts / "models" / "gnn_metrics.json"),
        "threshold": threshold,
        "model_name": model_name,
        "split": args.split,
        "snapshot_cutoff": cutoff or "full graph",
        "packages": {
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "n_alerts": len(alerts),
        "created_at": created_at,
    }
    (alerts_dir / "investigation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Report.
    fraud_alerts = sum(1 for a in alerts if labels_by_tx.get(a["transaction_id"], 0) == 1)
    lines = [
        "# Investigation Report (Phase 7)",
        "",
        f"Model `{model_name}` (Phase 6) scored the **{args.split}** split on the snapshot with cutoff "
        f"`{cutoff or 'full graph'}`. Frozen threshold **{threshold:.4f}** was read from Phase 6 "
        "metrics — it was never re-selected here.",
        "",
        "## Summary",
        "",
        f"- Transactions scored: **{len(scores):,}**",
        f"- Alerts at/above threshold: **{len(alerts)}** ({fraud_alerts} fraud, "
        f"{len(alerts) - fraud_alerts} to review as likely false positives)",
        f"- Evidence rules enabled: {', '.join(sorted(evidence_cfg))}",
        f"- Neighbourhood bounds: {neighbourhood_cfg['max_hops']} hops, "
        f"{neighbourhood_cfg['max_nodes']} nodes, {neighbourhood_cfg['max_per_type']} per type",
        "",
        "## Evidence frequency",
        "",
        *_evidence_frequency_rows(alerts, labels_by_tx),
        "",
        "## Alert walkthroughs",
        "",
        "Ground-truth labels below are for *reporting only* — the model and the evidence rules "
        "never see them.",
        "",
    ]
    for alert, ctx_label in zip(
        _pick_walkthrough(alerts, labels_by_tx),
        (
            "True positive with shared-device evidence",
            "Other fraud pattern",
            "False positive (review candidate)",
        ),
        strict=False,
    ):
        lines += _render_alert_section(alert, labels_by_tx, ctx_label)

    # Path examples for the top alert, to show ranked retrieval.
    if alerts:
        top = alerts[0]["transaction_id"]
        partners = shared_device_partners(ctx, top, limit=5)
        chains = transfer_chain(
            ctx, top, window_hours=float(evidence_cfg["layering_chain"]["window_hours"]), limit=3
        )
        lines += [
            "## Ranked paths for the top alert",
            "",
            f"Transaction `{top}`:",
            "",
        ]
        if partners:
            lines.append("- Shared-device paths: " + "; ".join(" → ".join(p.entity_ids) for p in partners))
        else:
            lines.append("- Shared-device paths: none")
        if chains:
            lines.append("- Transfer chains: " + "; ".join(" → ".join(p.entity_ids) for p in chains))
        else:
            lines.append("- Transfer chains: none")
        lines.append("")

    lines += [
        "## Review workflow",
        "",
        "Every alert starts as `NEW`. A reviewer moves it to `IN_REVIEW`, then to `CLEARED` or "
        "`CONFIRMED_FRAUD` via `graphshield.investigation.ReviewStore` "
        "(`artifacts/alerts/review_status.json`). Illegal transitions raise — the workflow is "
        "auditable, not advisory.",
        "",
        "## Anti-fabrication guarantees",
        "",
        "- Every evidence description interpolates only values stored in its `facts` dict; "
        "tests re-derive each number from facts (`tests/investigation/`).",
        "- Evidence reads only the point-in-time snapshot: a transaction after the cutoff has "
        "no attribute row and cannot be cited.",
        "- No LLM generates evidence text; GNNExplainer-style explainers are a deferred "
        "evaluation item, not a source of facts.",
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Alerts: {alerts_dir / 'alerts.json'}")
    print(f"Manifest: {alerts_dir / 'investigation_manifest.json'}")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
