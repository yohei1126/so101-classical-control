"""Aggregate run-record/1 logs and export ACT vs Classical comparison artifacts (Issue #42)."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .conditions import DEFAULT_CONDITIONS_PATH, load_conditions
from .preflight import check_runs_comparable
from .run_log import load_record

__all__ = [
    "GroupSummary",
    "export_comparison_bundle",
    "load_records_from_dir",
    "render_comparison_figure",
    "render_comparison_markdown",
    "summarize_records",
    "write_comparison_csv",
]


@dataclass(frozen=True)
class GroupSummary:
    """Aggregated metrics for one ``(runner.kind, environment, dry_run)`` group."""

    label: str
    runner_kind: str
    environment: str
    dry_run: bool
    n_runs: int
    evaluated_runs: int
    success_count: int
    success_rate: float | None
    completion_time_median_s: float | None
    completion_time_min_s: float | None
    completion_time_max_s: float | None
    logged_steps_median: float | None
    control_hz: float | None
    joint_limit_clamps_total: int | None
    delta_limit_trips_total: int | None


def load_records_from_dir(directory: str | Path) -> list[dict[str, Any]]:
    """Load all ``run-record/1`` JSON files in ``directory`` (sorted by filename)."""
    folder = Path(directory)
    if not folder.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith("_commands.json") or path.name.endswith("_trajectory.json"):
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict) or raw.get("schema_version") != "run-record/1":
            continue
        records.append(load_record(path))
    return records


def _group_label(runner_kind: str, environment: str, dry_run: bool) -> str:
    kind_label = "ACT" if runner_kind == "act" else runner_kind.capitalize()
    suffix = ", dry-run" if dry_run else ""
    return f"{kind_label} ({environment}{suffix})"


def summarize_records(records: Sequence[Mapping[str, Any]]) -> list[GroupSummary]:
    """Compute exact per-group summary statistics from ``run-record/1`` mappings."""
    buckets: dict[tuple[str, str, bool], list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        runner_kind = str(rec["runner"]["kind"])
        environment = str(rec["environment"])
        extra = rec["metrics"].get("extra") or {}
        dry_run = bool(extra.get("dry_run", False))
        buckets[(runner_kind, environment, dry_run)].append(rec)

    summaries: list[GroupSummary] = []
    for key in sorted(buckets):
        runner_kind, environment, dry_run = key
        group = buckets[key]
        successes = [
            rec["metrics"]["success"]
            for rec in group
            if rec["metrics"]["success"] is not None
        ]
        evaluated = len(successes)
        success_count = sum(1 for item in successes if item is True)
        success_rate = (success_count / evaluated) if evaluated > 0 else None

        times = [
            float(rec["metrics"]["completion_time_s"])
            for rec in group
            if rec["metrics"]["completion_time_s"] is not None
        ]
        steps = [
            float(rec["metrics"]["logged_steps"])
            for rec in group
            if rec["metrics"]["logged_steps"] is not None
        ]
        hz_values = [
            float(rec["control_hz"])
            for rec in group
            if rec.get("control_hz") is not None
        ]

        clamp_values = [
            int(rec["metrics"]["extra"]["joint_limit_clamps"])
            for rec in group
            if isinstance(rec["metrics"].get("extra"), Mapping)
            and rec["metrics"]["extra"].get("joint_limit_clamps") is not None
        ]
        trip_values = [
            int(rec["metrics"]["extra"]["delta_limit_trips"])
            for rec in group
            if isinstance(rec["metrics"].get("extra"), Mapping)
            and rec["metrics"]["extra"].get("delta_limit_trips") is not None
        ]

        summaries.append(
            GroupSummary(
                label=_group_label(runner_kind, environment, dry_run),
                runner_kind=runner_kind,
                environment=environment,
                dry_run=dry_run,
                n_runs=len(group),
                evaluated_runs=evaluated,
                success_count=success_count,
                success_rate=success_rate,
                completion_time_median_s=statistics.median(times) if times else None,
                completion_time_min_s=min(times) if times else None,
                completion_time_max_s=max(times) if times else None,
                logged_steps_median=statistics.median(steps) if steps else None,
                control_hz=statistics.median(hz_values) if hz_values else None,
                joint_limit_clamps_total=sum(clamp_values) if clamp_values else None,
                delta_limit_trips_total=sum(trip_values) if trip_values else None,
            )
        )
    return summaries


def _fmt(value: float | None, spec: str = ".2f", fallback: str = "N/A") -> str:
    if value is None:
        return fallback
    return format(value, spec)


def render_comparison_markdown(
    groups: Sequence[GroupSummary],
    *,
    compare_notes: Sequence[str] = (),
) -> str:
    """Render a deterministic Markdown summary table for ACT vs Classical runs."""
    lines: list[str] = [
        "# ACT vs Classical Control Comparison Summary",
        "",
        "| Group | Runs | Evaluated | Successes | Success Rate | "
        "Median Time (s) | Median Steps | Control Hz | Clamps / Trips |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for g in groups:
        rate_str = (
            f"{100.0 * g.success_rate:.1f}%"
            if g.success_rate is not None
            else "N/A (pending)"
        )
        safety_str = (
            f"{g.joint_limit_clamps_total} / {g.delta_limit_trips_total}"
            if g.joint_limit_clamps_total is not None and g.delta_limit_trips_total is not None
            else "N/A"
        )
        lines.append(
            f"| {g.label} | {g.n_runs} | {g.evaluated_runs} | {g.success_count} | "
            f"{rate_str} | {_fmt(g.completion_time_median_s)} | "
            f"{_fmt(g.logged_steps_median, '.0f')} | {_fmt(g.control_hz, '.1f')} | "
            f"{safety_str} |"
        )
    if compare_notes:
        lines.extend(["", "## `so101-preflight compare` Diagnostics", ""])
        for note in compare_notes:
            lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def write_comparison_csv(groups: Sequence[GroupSummary], path: str | Path) -> Path:
    """Write ``groups`` to a CSV file at ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "label",
        "runner_kind",
        "environment",
        "dry_run",
        "n_runs",
        "evaluated_runs",
        "success_count",
        "success_rate",
        "completion_time_median_s",
        "completion_time_min_s",
        "completion_time_max_s",
        "logged_steps_median",
        "control_hz",
        "joint_limit_clamps_total",
        "delta_limit_trips_total",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for g in groups:
            writer.writerow(
                {
                    "label": g.label,
                    "runner_kind": g.runner_kind,
                    "environment": g.environment,
                    "dry_run": g.dry_run,
                    "n_runs": g.n_runs,
                    "evaluated_runs": g.evaluated_runs,
                    "success_count": g.success_count,
                    "success_rate": "" if g.success_rate is None else f"{g.success_rate:.4f}",
                    "completion_time_median_s": (
                        ""
                        if g.completion_time_median_s is None
                        else f"{g.completion_time_median_s:.3f}"
                    ),
                    "completion_time_min_s": (
                        "" if g.completion_time_min_s is None else f"{g.completion_time_min_s:.3f}"
                    ),
                    "completion_time_max_s": (
                        "" if g.completion_time_max_s is None else f"{g.completion_time_max_s:.3f}"
                    ),
                    "logged_steps_median": (
                        "" if g.logged_steps_median is None else f"{g.logged_steps_median:.1f}"
                    ),
                    "control_hz": "" if g.control_hz is None else f"{g.control_hz:.2f}",
                    "joint_limit_clamps_total": (
                        "" if g.joint_limit_clamps_total is None else g.joint_limit_clamps_total
                    ),
                    "delta_limit_trips_total": (
                        "" if g.delta_limit_trips_total is None else g.delta_limit_trips_total
                    ),
                }
            )
    return out_path


def render_comparison_figure(groups: Sequence[GroupSummary], path: str | Path) -> Path:
    """Render a headless matplotlib comparison PNG to ``path``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [g.label for g in groups] or ["No runs"]
    total_runs = [g.n_runs for g in groups] or [0]
    evaluated_runs = [g.evaluated_runs for g in groups] or [0]
    success_counts = [g.success_count for g in groups] or [0]
    median_steps = [g.logged_steps_median or 0.0 for g in groups] or [0.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    x = list(range(len(labels)))

    ax1.bar(x, total_runs, width=0.55, color="#cbd5e1", label="Total runs")
    ax1.bar(x, evaluated_runs, width=0.55, color="#60a5fa", label="Evaluated")
    ax1.bar(x, success_counts, width=0.55, color="#16a34a", label="Success")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Run count")
    ax1.set_title("Run Volume & Evaluated Successes")
    ax1.legend(frameon=False, fontsize=8)

    ax2.bar(x, median_steps, width=0.5, color="#0ea5e9")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Median logged steps")
    ax2.set_title("Median Episode Steps")

    fig.suptitle("SO-101 layout39: ACT vs Classical Control", fontsize=11)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def export_comparison_bundle(
    *,
    act_dir: str | Path | None = None,
    classical_dir: str | Path | None = None,
    sim_dir: str | Path | None = None,
    out_dir: str | Path = Path("results"),
    conditions_path: str | Path = DEFAULT_CONDITIONS_PATH,
) -> dict[str, Path]:
    """Load ACT/Classical records and export Markdown, CSV, and PNG comparison artifacts."""
    act_records = load_records_from_dir(act_dir) if act_dir is not None else []
    classical_records = load_records_from_dir(classical_dir) if classical_dir is not None else []
    sim_records = load_records_from_dir(sim_dir) if sim_dir is not None else []

    all_records = [*act_records, *classical_records, *sim_records]
    groups = summarize_records(all_records)

    compare_notes: list[str] = []
    if act_records and classical_records:
        conditions = load_conditions(conditions_path)
        checks = check_runs_comparable(act_records[0], classical_records[0], conditions)
        for item in checks:
            compare_notes.append(f"[{item.status.value.upper()}] `{item.check_id}`: {item.message}")

    out_folder = Path(out_dir)
    out_folder.mkdir(parents=True, exist_ok=True)
    md_path = out_folder / "comparison_summary.md"
    md_path.write_text(
        render_comparison_markdown(groups, compare_notes=compare_notes),
        encoding="utf-8",
    )
    csv_path = write_comparison_csv(groups, out_folder / "comparison_summary.csv")
    png_path = render_comparison_figure(groups, out_folder / "comparison_summary.png")
    return {"markdown": md_path, "csv": csv_path, "png": png_path}
