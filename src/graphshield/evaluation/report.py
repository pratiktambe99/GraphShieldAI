"""Render baseline evaluation results to a Markdown report.

The report is generated data, not hand-written prose: every number comes
from the metrics bundles produced during the experiment run, so the report
can never drift from the artefacts.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def _fmt(value: Any, digits: int = 4) -> str:
    """Format a metric value compactly for tables."""
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def render_baseline_report(
    results: dict[str, dict[str, dict[str, Any]]],
    *,
    git_commit: str,
    dataset_dir: str,
    config_path: str,
    title: str = "Baseline Model Report (Phase 5)",
    extra_sections: str = "",
) -> str:
    """Build the full evaluation report.

    Args:
        results: ``{model_name: {split_name: metrics_bundle}}`` where
            ``split_name`` is ``validation`` or ``test``.
        git_commit: commit the experiment ran on.
        dataset_dir: dataset location recorded for reproducibility.
        config_path: baseline config file recorded for reproducibility.
        title: report heading (Phase 5 baselines, Phase 6 GNNs, ...).
        extra_sections: optional Markdown appended after the scenario table
            (used for Phase 6 snapshot-strategy and error-analysis notes).

    Returns:
        Markdown document text.
    """
    lines: list[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"_Generated {datetime.now(UTC).isoformat(timespec='seconds')}_")
    lines.append("")
    lines.append(
        "Synthetic data only — experimental PoC. Accuracy is reported but never the "
        "headline metric; prevalence and sample counts accompany every split."
    )
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append(f"- Git commit: `{git_commit}`")
    lines.append(f"- Dataset: `{dataset_dir}`")
    lines.append(f"- Config: `{config_path}`")
    lines.append("")

    for split_name in ("validation", "test"):
        lines.append(f"## Split: {split_name}")
        lines.append("")
        if not any(split_name in bundles for bundles in results.values()):
            lines.append("_Not evaluated._")
            lines.append("")
            continue
        lines.append(
            "| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | "
            "P@K | R@K | Threshold | Fraud caught | Prevalence |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for model_name, bundles in results.items():
            if split_name not in bundles:
                continue
            m = bundles[split_name]
            lines.append(
                "| {model} | {pr} | {roc} | {prec} | {rec} | {f1} | {fpr} | "
                "{pk} | {rk} | {thr} | {caught}/{npos} | {prev} |".format(
                    model=model_name,
                    pr=_fmt(m["pr_auc"]),
                    roc=_fmt(m["roc_auc"]),
                    prec=_fmt(m["precision"]),
                    rec=_fmt(m["recall"]),
                    f1=_fmt(m["f1"]),
                    fpr=_fmt(m["fpr"]),
                    pk=_fmt(m["precision_at_k"]),
                    rk=_fmt(m["recall_at_k"]),
                    thr=_fmt(m["threshold"], 3),
                    caught=m["true_positives"],
                    npos=m["n_positives"],
                    prev=_fmt(m["prevalence"], 4),
                )
            )
        lines.append("")
        first_bundle = next(bundles[split_name] for bundles in results.values() if split_name in bundles)
        lines.append(
            f"K (analyst review capacity) = {first_bundle['k_review']}; "
            f"samples = {first_bundle['n_samples']}, fraud = {first_bundle['n_positives']}."
        )
        lines.append("")

    lines.append("## Per-scenario recall (test split, frozen thresholds)")
    lines.append("")
    lines.append("| Model | Scenario | Fraud | Caught | Recall |")
    lines.append("|---|---|---|---|---|")
    any_scenario = False
    for model_name, bundles in results.items():
        if "test" not in bundles or "by_scenario" not in bundles["test"]:
            continue
        for row in bundles["test"]["by_scenario"]:
            any_scenario = True
            lines.append(
                f"| {model_name} | {row['scenario']} | {row['n_fraud']} | "
                f"{row['caught_at_threshold']} | {_fmt(row['recall'], 3)} |"
            )
    if not any_scenario:
        lines.append("| _none_ | | | | |")
    lines.append("")
    if extra_sections.strip():
        lines.append(extra_sections.strip())
        lines.append("")
    return "\n".join(lines)
