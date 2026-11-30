"""Command-line entries for dry-run and guarded real-robot execution (Issue #42)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..control.runner import execute_trajectory
from ..eval.conditions import DEFAULT_CONDITIONS_PATH, load_conditions, lookup
from ..eval.run_log import Unavailable, build_record, write_record
from ..planning import plan_pick_and_place_trajectory
from ..sim.scene import scene_xml_path
from .backend import DEFAULT_CALIBRATION_PATH, DEFAULT_PORT, RealBackend

__all__ = [
    "dry_run_main",
    "layout39_target_poses",
    "real_run_main",
    "run_layout39_on_real_backend",
]


def layout39_target_poses(
    conditions_path: str | Path = DEFAULT_CONDITIONS_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(sponge_pose, paper_pose)`` in base frame from ``layout39_conditions.json``."""
    conditions = load_conditions(conditions_path)
    placement = lookup(conditions, "layout_geometry.real_sponge_paper_placement")
    sim_xy = placement["sim_frame_xy_m"]
    sponge_z = 0.5 * float(placement["sponge"]["height_cm"]) / 100.0
    sponge_pose = np.eye(4, dtype=np.float64)
    sponge_pose[:3, 3] = [float(sim_xy["sponge"][0]), float(sim_xy["sponge"][1]), sponge_z]
    paper_pose = np.eye(4, dtype=np.float64)
    paper_pose[:3, 3] = [float(sim_xy["paper"][0]), float(sim_xy["paper"][1]), 0.001]
    return sponge_pose, paper_pose


def run_layout39_on_real_backend(
    backend: RealBackend,
    *,
    dt_s: float = 0.02,
    settle_s: float = 0.5,
    conditions_path: str | Path = DEFAULT_CONDITIONS_PATH,
    out_dir: str | Path | None = None,
    move_home_first: bool = False,
    home_duration_s: float = 4.0,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    """Plan and execute the default ``layout39`` trajectory and log ``run-record/1``."""
    backend.connect()
    if move_home_first:
        backend.move_to_home(duration_s=home_duration_s)

    sponge_pose, paper_pose = layout39_target_poses(conditions_path)
    start_time = backend.time_s
    trajectory = plan_pick_and_place_trajectory(
        sponge_pose,
        paper_pose,
        backend.read_joint_positions(),
        backend.joint_limits,
        dt_s=dt_s,
    )
    _commanded, _measured, timestamps = execute_trajectory(backend, trajectory)
    backend.step(settle_s)
    completion_time_s = backend.time_s - start_time

    stats = backend.safety_stats
    cal_path = backend.calibration_path
    calibration_slot: Path | Unavailable = (
        cal_path
        if cal_path.is_file()
        else Unavailable("real calibration file not present at logged path")
    )

    record = build_record(
        environment="so101_real",
        runner_kind="classical",
        runner_name="classical_pick_and_place",
        control_hz=1.0 / dt_s,
        artifacts={
            "policy": Unavailable("classical control does not use a learned policy"),
            "condition": Path(conditions_path),
            "mjcf": scene_xml_path(),
            "calibration": calibration_slot,
        },
        metrics={
            "success": None,
            "completion_time_s": completion_time_s,
            "final_sponge_position_m": None,
            "final_paper_position_m": None,
            "logged_steps": len(timestamps),
            "video_frames": None,
            "notes": (
                ["dry_run=True; no motor commands sent to hardware"]
                if backend.dry_run
                else None
            ),
            "extra": {
                "backend": "so101_real",
                "dry_run": backend.dry_run,
                "commands_logged": stats.commands_logged,
                "joint_limit_clamps": stats.joint_limit_clamps,
                "delta_limit_trips": stats.delta_limit_trips,
                "max_observed_step_delta_rad": stats.max_observed_step_delta_rad,
            },
        },
    )

    record_path: Path | None = None
    commands_path: Path | None = None
    if out_dir is not None:
        out_folder = Path(out_dir)
        record_path = write_record(record, out_folder)
        commands_path = out_folder / f"{record['run_id']}_commands.json"
        commands_payload = [asdict(entry) for entry in backend.command_log]
        commands_path.write_text(
            json.dumps(commands_payload, indent=2) + "\n", encoding="utf-8"
        )
    return record, record_path, commands_path


def dry_run_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``so101-real-dry-run`` (never writes to the motor bus)."""
    parser = argparse.ArgumentParser(
        prog="so101-real-dry-run",
        description="Run the default layout39 plan on RealBackend in --dry-run mode.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/real_dry_run"),
        help="Directory to write run-record/1 JSON and logged commands.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help="Path to LeRobot follower calibration JSON.",
    )
    parser.add_argument(
        "--conditions",
        type=Path,
        default=DEFAULT_CONDITIONS_PATH,
        help="Path to layout39_conditions.json.",
    )
    parser.add_argument("--dt", type=float, default=0.02, help="Control step dt in seconds.")
    args = parser.parse_args(argv)

    with RealBackend(
        dry_run=True,
        calibration_path=args.calibration,
        conditions_path=args.conditions,
    ) as backend:
        record, record_path, commands_path = run_layout39_on_real_backend(
            backend,
            dt_s=args.dt,
            conditions_path=args.conditions,
            out_dir=args.out,
        )
        stats = backend.safety_stats

    print(f"dry_run: {record['metrics']['extra']['dry_run']}")
    print(f"backend: {record['metrics']['extra']['backend']}")
    print(f"commands_logged: {stats.commands_logged}")
    print(f"max_observed_step_delta_rad: {stats.max_observed_step_delta_rad:.6f}")
    print(f"joint_limit_clamps: {stats.joint_limit_clamps}")
    print(f"delta_limit_trips: {stats.delta_limit_trips}")
    if record_path is not None:
        print(f"run_record: {record_path}")
    if commands_path is not None:
        print(f"command_log: {commands_path}")
    return 0


def real_run_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``so101-real-run`` (requires ``--i-am-at-the-robot``)."""
    parser = argparse.ArgumentParser(
        prog="so101-real-run",
        description="Move the physical SO-101 to home at low speed and run the layout39 plan.",
    )
    parser.add_argument(
        "--i-am-at-the-robot",
        action="store_true",
        help="Required explicit confirmation before enabling motor commands.",
    )
    parser.add_argument("--port", default=DEFAULT_PORT, help="Serial port for SO101Follower.")
    parser.add_argument("--robot-id", default="follower", help="LeRobot robot calibration id.")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help="Path to LeRobot follower calibration JSON.",
    )
    parser.add_argument(
        "--conditions",
        type=Path,
        default=DEFAULT_CONDITIONS_PATH,
        help="Path to layout39_conditions.json.",
    )
    parser.add_argument(
        "--home-duration-s",
        type=float,
        default=4.0,
        help="Duration in seconds for the initial low-speed move to home.",
    )
    parser.add_argument("--dt", type=float, default=0.02, help="Control step dt in seconds.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/real_runs"),
        help="Directory to write run-record/1 JSON and logged commands.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Disable motor torque on disconnect (support the arm by hand).",
    )
    args = parser.parse_args(argv)

    if not args.i_am_at_the_robot:
        print(
            "error: refusing to move physical SO-101 without --i-am-at-the-robot",
            file=sys.stderr,
        )
        return 2

    with RealBackend(
        port=args.port,
        robot_id=args.robot_id,
        calibration_path=args.calibration,
        conditions_path=args.conditions,
        dry_run=False,
        disable_torque_on_disconnect=args.release,
    ) as backend:
        record, record_path, commands_path = run_layout39_on_real_backend(
            backend,
            dt_s=args.dt,
            conditions_path=args.conditions,
            out_dir=args.out,
            move_home_first=True,
            home_duration_s=args.home_duration_s,
        )
        stats = backend.safety_stats

    print(f"commands_logged: {stats.commands_logged}")
    print(f"max_observed_step_delta_rad: {stats.max_observed_step_delta_rad:.6f}")
    print(f"joint_limit_clamps: {stats.joint_limit_clamps}")
    print(f"delta_limit_trips: {stats.delta_limit_trips}")
    if record_path is not None:
        print(f"run_record: {record_path}")
    if commands_path is not None:
        print(f"command_log: {commands_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(dry_run_main())
