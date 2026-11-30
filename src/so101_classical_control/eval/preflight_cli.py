"""Command line for the comparison preflight (Issue #36).

Run ``uv run python -m so101_classical_control.eval.preflight_cli --help`` or the
installed ``so101-preflight`` script. Exit status: 0 when nothing failed (pending
items are printed; ``--strict`` turns pending, or a run where no check decided
anything, into a failure), 1 when a check or the condition-file validation failed,
2 for a usage error or an input file that cannot be read or is not a valid record
or trajectory.

Trajectory file (JSON) for ``check-run``::

    {"unit": "rad",
     "joint_names": ["shoulder_pan", ...],
     "measured_positions": [[...], ...],        # optional, one row per step
     "commanded_targets": [[...], ...]}         # optional, one row per step

``unit`` must be ``"rad"``, the unit this repository uses for joint positions
(docs/architecture.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .act_import import ImportPending, import_act_real_eval
from .comparison_summary import export_comparison_bundle
from .conditions import DEFAULT_CONDITIONS_PATH, load_conditions, validate_conditions
from .preflight import CheckResult, Status, check_run, check_runs_comparable, overall_status
from .run_log import load_record, write_record


def _print_results(results: Sequence[CheckResult]) -> None:
    for result in results:
        print(f"[{result.status.value.upper():7}] {result.check_id}: {result.message}")
        print(f"          source: {result.source}")


def _exit_code(results: Sequence[CheckResult], strict: bool) -> int:
    status = overall_status(results)
    print(f"overall: {status.value}")
    if status is Status.FAIL or (strict and status in (Status.PENDING, Status.SKIPPED)):
        return 1
    return 0


def _columns(rows: Any, names: Sequence[str]) -> dict[str, list[float]]:
    if not isinstance(rows, list) or any(
        not isinstance(row, list) or len(row) != len(names) for row in rows
    ):
        raise ValueError("each trajectory row must be a list with one value per joint")
    return {name: [row[index] for row in rows] for index, name in enumerate(names)}


def _load_trajectory(
    path: Path,
) -> tuple[
    dict[str, list[float]] | None,
    dict[str, list[float]] | None,
    float | None,
    list[float] | None,
]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("unit") != "rad":
        raise ValueError("trajectory unit must be 'rad'")
    names = data.get("joint_names")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("trajectory needs joint_names")
    measured = data.get("measured_positions")
    commanded = data.get("commanded_targets")
    dt = data.get("dt_s", data.get("dt"))
    timestamps = data.get("timestamps_s", data.get("timestamps"))
    return (
        _columns(measured, names) if measured is not None else None,
        _columns(commanded, names) if commanded is not None else None,
        dt,
        timestamps,
    )


def _cmd_validate_conditions(args: argparse.Namespace) -> int:
    report = validate_conditions(load_conditions(args.conditions))
    for error in report.errors:
        print(f"[ERROR  ] {error}")
    for item in report.pending:
        print(f"[PENDING] {item.path}: 保留 - {item.reason}")
    print(f"valid: {report.ok}; pending values: {len(report.pending)}")
    if not report.ok or (args.strict and report.pending):
        return 1
    return 0


def _cmd_check_run(args: argparse.Namespace) -> int:
    record = load_record(args.record)
    positions = commands = None
    traj_dt: float | None = None
    timestamps: list[float] | None = None
    if args.trajectory is not None:
        positions, commands, traj_dt, timestamps = _load_trajectory(args.trajectory)
    dynamics_positions = None
    if args.check_dynamics:
        if args.trajectory is None:
            raise ValueError("--check-dynamics requires --trajectory")
        dynamics_positions = commands if commands is not None else positions
        if dynamics_positions is None:
            dynamics_positions = {}
    dt_s = args.dt if args.dt is not None else traj_dt
    results = check_run(
        record,
        positions_rad=positions,
        targets_rad=commands,
        dynamics_positions_rad=dynamics_positions,
        dt_s=dt_s,
        timestamps_s=timestamps,
    )
    _print_results(results)
    return _exit_code(results, args.strict)


def _cmd_compare(args: argparse.Namespace) -> int:
    conditions = load_conditions(args.conditions)
    results = check_runs_comparable(load_record(args.a), load_record(args.b), conditions)
    _print_results(results)
    return _exit_code(results, args.strict)


def _cmd_import_act(args: argparse.Namespace) -> int:
    records = import_act_real_eval(args.source, logs_dir=args.logs_dir, trials_path=args.trials)
    args.out.mkdir(parents=True, exist_ok=True)
    for record in records:
        path = write_record(record, args.out)
        success = record["metrics"]["success"]
        print(f"wrote {path.name} success={success!s} steps={record['metrics']['logged_steps']}")
    print(f"imported {len(records)} run record(s)")
    return 0


def _cmd_export_comparison(args: argparse.Namespace) -> int:
    outputs = export_comparison_bundle(
        act_dir=args.act_dir,
        classical_dir=args.classical_dir,
        sim_dir=args.sim_dir,
        out_dir=args.out_dir,
        conditions_path=args.conditions,
    )
    for kind, path in outputs.items():
        print(f"{kind}: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="so101-preflight", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--strict", action="store_true", help="treat pending (保留) as failure")
        p.add_argument(
            "--conditions",
            type=Path,
            default=DEFAULT_CONDITIONS_PATH,
            help="condition file (default: the packaged layout39 file)",
        )

    p_cond = sub.add_parser("validate-conditions", help="validate the condition file")
    add_common(p_cond)
    p_cond.set_defaults(handler=_cmd_validate_conditions)

    p_run = sub.add_parser("check-run", help="run the single-run checks on one run record")
    add_common(p_run)
    p_run.add_argument("--record", type=Path, required=True)
    p_run.add_argument("--trajectory", type=Path, help="trajectory JSON (see module docstring)")
    p_run.add_argument(
        "--check-dynamics",
        action="store_true",
        help="run the MuJoCo inverse-dynamics torque feasibility check on --trajectory",
    )
    p_run.add_argument(
        "--dt",
        type=float,
        default=None,
        help="timestep in seconds for --check-dynamics (overrides trajectory dt)",
    )
    p_run.set_defaults(handler=_cmd_check_run)

    p_cmp = sub.add_parser(
        "compare",
        help="decide whether two run records are comparable "
        "(--conditions is only used to report pending values; the hashes in the records decide)",
    )
    add_common(p_cmp)
    p_cmp.add_argument("--a", type=Path, required=True)
    p_cmp.add_argument("--b", type=Path, required=True)
    p_cmp.set_defaults(handler=_cmd_compare)

    p_imp = sub.add_parser("import-act", help="import ACT live-eval logs as run records")
    p_imp.add_argument("--source", type=Path, required=True, help="eval folder or log folder")
    p_imp.add_argument("--logs-dir", type=Path, default=None)
    p_imp.add_argument("--trials", type=Path, default=None, help="optional trials.json sidecar")
    p_imp.add_argument("--out", type=Path, required=True, help="directory for run-record JSON")
    p_imp.set_defaults(handler=_cmd_import_act)

    p_exp = sub.add_parser(
        "export-comparison",
        help="export ACT vs Classical comparison Markdown, CSV, and PNG summary",
    )
    add_common(p_exp)
    p_exp.add_argument(
        "--act-dir",
        type=Path,
        default=Path("results/act_real_eval"),
        help="directory of ACT run-record/1 JSONs",
    )
    p_exp.add_argument(
        "--classical-dir",
        type=Path,
        default=Path("results/real_runs"),
        help="directory of classical real run-record/1 JSONs",
    )
    p_exp.add_argument(
        "--sim-dir",
        type=Path,
        default=None,
        help="optional directory of classical simulation run-record/1 JSONs",
    )
    p_exp.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results"),
        help="output directory for comparison_summary.{md,csv,png}",
    )
    p_exp.set_defaults(handler=_cmd_export_comparison)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit status."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ImportPending as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
