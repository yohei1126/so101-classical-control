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

from ..backend import JOINT_NAMES, RobotBackend  # noqa: F401
from ..control.runner import execute_trajectory
from ..eval.conditions import DEFAULT_CONDITIONS_PATH, load_conditions, lookup
from ..eval.run_log import Unavailable, build_record, write_record
from ..planning import plan_pick_and_place_trajectory
from ..sim.scene import scene_xml_path
from .backend import DEFAULT_CALIBRATION_PATH, DEFAULT_PORT, RealBackend, radians_to_lerobot
from .joint_map import validate_joint_map, validate_joint_map_for_hardware

__all__ = [
    "default_real_dt_s",
    "dry_run_main",
    "layout39_target_poses",
    "real_run_main",
    "run_home_only_on_real_backend",
    "run_layout39_on_real_backend",
]


def default_real_dt_s(conditions_path: str | Path = DEFAULT_CONDITIONS_PATH) -> float:
    """Return ``1.0 / control.real_hz`` from ``layout39_conditions.json``."""
    conditions = load_conditions(conditions_path)
    real_hz = float(lookup(conditions, "control.real_hz"))
    if real_hz <= 0:
        raise ValueError(f"control.real_hz must be positive, got {real_hz!r}")
    return 1.0 / real_hz


def _parse_success_flag(value: str) -> bool | None:
    if value == "true":
        return True
    if value == "false":
        return False
    if value == "pending":
        return None
    raise ValueError(f"invalid --success value {value!r}")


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
    dt_s: float | None = None,
    settle_s: float = 0.5,
    conditions_path: str | Path = DEFAULT_CONDITIONS_PATH,
    out_dir: str | Path | None = None,
    move_home_first: bool = False,
    home_duration_s: float = 4.0,
    success: bool | None = None,
    video_basename: str | None = None,
    notes: Sequence[str] | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    """Plan and execute the default ``layout39`` trajectory and log ``run-record/1``.

    Live hardware execution of the MJCF pick-and-place plan is refused unless
    ``backend`` is configured with ``mode="plan"`` and a validated joint map
    whose residuals are within :data:`MAX_JOINT_MAP_RESIDUAL_RAD` and whose
    ``robot_id`` / ``calibration_sha256`` match the active calibration.
    """
    if not backend.dry_run:
        if backend.mode != "plan" or backend.joint_map is None:
            raise RuntimeError(
                "refusing to run MJCF pick-and-place plan on live hardware: "
                "MJCF-to-LeRobot zero/sign correspondence is unverified; "
                "pass mode='plan' with a validated joint_map_path"
            )
        validate_joint_map(backend.joint_map)
        if backend.joint_map_path is not None:
            validate_joint_map_for_hardware(
                backend.joint_map_path,
                robot_id=backend.robot_id,
                calibration_path=backend.calibration_path,
            )
    resolved_dt_s = float(dt_s) if dt_s is not None else default_real_dt_s(conditions_path)
    backend.connect()
    if move_home_first:
        backend.move_to_home(duration_s=home_duration_s, hz=1.0 / resolved_dt_s)

    sponge_pose, paper_pose = layout39_target_poses(conditions_path)
    start_time = backend.time_s
    trajectory = plan_pick_and_place_trajectory(
        sponge_pose,
        paper_pose,
        backend.read_joint_positions(),
        backend.joint_limits,
        dt_s=resolved_dt_s,
    )
    commanded, measured, timestamps = execute_trajectory(backend, trajectory)
    backend.step(settle_s)
    completion_time_s = backend.time_s - start_time

    stats = backend.safety_stats
    cal_path = backend.calibration_path
    calibration_slot: Path | Unavailable = (
        cal_path
        if cal_path.is_file()
        else Unavailable("real calibration file not present at logged path")
    )

    notes_list: list[str] = []
    if backend.dry_run:
        notes_list.append("dry_run=True; no motor commands sent to hardware")
    if notes:
        notes_list.extend(str(item) for item in notes)

    extra: dict[str, Any] = {
        "backend": "so101_real",
        "dry_run": backend.dry_run,
        "commands_logged": stats.commands_logged,
        "joint_limit_clamps": stats.joint_limit_clamps,
        "delta_limit_trips": stats.delta_limit_trips,
        "max_observed_step_delta_rad": stats.max_observed_step_delta_rad,
    }
    if video_basename is not None:
        extra["video_basename"] = video_basename

    record = build_record(
        environment="so101_real",
        runner_kind="classical",
        runner_name="classical_pick_and_place",
        control_hz=1.0 / resolved_dt_s,
        artifacts={
            "policy": Unavailable("classical control does not use a learned policy"),
            "condition": Path(conditions_path),
            "mjcf": scene_xml_path(),
            "calibration": calibration_slot,
        },
        metrics={
            "success": success,
            "completion_time_s": completion_time_s,
            "final_sponge_position_m": None,
            "final_paper_position_m": None,
            "logged_steps": len(timestamps),
            "video_frames": None,
            "notes": notes_list or None,
            "extra": extra,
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
        trajectory_path = out_folder / f"{record['run_id']}_trajectory.json"
        trajectory_payload = {
            "unit": "rad",
            "joint_names": list(JOINT_NAMES),
            "timestamps_s": timestamps,
            "measured_positions": [
                [measured[name][i] for name in JOINT_NAMES] for i in range(len(timestamps))
            ],
            "commanded_targets": [
                [commanded[name][i] for name in JOINT_NAMES] for i in range(len(timestamps))
            ],
        }
        trajectory_path.write_text(
            json.dumps(trajectory_payload, indent=2) + "\n", encoding="utf-8"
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
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Control step dt in seconds (default: 1 / control.real_hz from conditions).",
    )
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
    print(f"control_hz: {record['control_hz']:.1f}")
    print(f"commands_logged: {stats.commands_logged}")
    print(f"max_observed_step_delta_rad: {stats.max_observed_step_delta_rad:.6f}")
    print(f"joint_limit_clamps: {stats.joint_limit_clamps}")
    print(f"delta_limit_trips: {stats.delta_limit_trips}")
    if record_path is not None:
        print(f"run_record: {record_path}")
    if commands_path is not None:
        print(f"command_log: {commands_path}")
    return 0


def run_home_only_on_real_backend(
    backend: RealBackend,
    *,
    duration_s: float = 4.0,
    hz: float | None = None,
    settle_s: float = 0.5,
    conditions_path: str | Path = DEFAULT_CONDITIONS_PATH,
    out_dir: str | Path | None = None,
    success: bool | None = None,
    video_basename: str | None = None,
    notes: Sequence[str] | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    """Command only ``initial_pose.real_commanded_home`` TARGET and log ``run-record/1``."""
    resolved_hz = float(hz) if hz is not None else 1.0 / default_real_dt_s(conditions_path)
    backend.connect()
    start_time = backend.time_s
    backend.move_to_home(duration_s=duration_s, hz=resolved_hz)
    backend.step(settle_s)
    completion_time_s = backend.time_s - start_time
    commanded_home_lerobot = radians_to_lerobot(backend.home_pose())
    readback_lerobot = radians_to_lerobot(backend.read_joint_positions())

    stats = backend.safety_stats
    cal_path = backend.calibration_path
    calibration_slot: Path | Unavailable = (
        cal_path
        if cal_path.is_file()
        else Unavailable("real calibration file not present at logged path")
    )

    notes_list: list[str] = ["home_only=True; pick-and-place plan disabled (保留)"]
    if backend.dry_run:
        notes_list.append("dry_run=True; no motor commands sent to hardware")
    if notes:
        notes_list.extend(str(item) for item in notes)

    extra: dict[str, Any] = {
        "backend": "so101_real",
        "mode": "home_only",
        "dry_run": backend.dry_run,
        "commands_logged": stats.commands_logged,
        "joint_limit_clamps": stats.joint_limit_clamps,
        "delta_limit_trips": stats.delta_limit_trips,
        "max_observed_step_delta_rad": stats.max_observed_step_delta_rad,
        "commanded_home_lerobot": commanded_home_lerobot,
        "readback_lerobot": readback_lerobot,
    }
    if video_basename is not None:
        extra["video_basename"] = video_basename

    record = build_record(
        environment="so101_real",
        runner_kind="classical",
        runner_name="real_home_only",
        control_hz=resolved_hz,
        artifacts={
            "policy": Unavailable("home-only bring-up does not use a learned policy"),
            "condition": Path(conditions_path),
            "mjcf": Unavailable("home-only bring-up commands sourced LeRobot TARGET, not MJCF"),
            "calibration": calibration_slot,
        },
        metrics={
            "success": success,
            "completion_time_s": completion_time_s,
            "final_sponge_position_m": None,
            "final_paper_position_m": None,
            "logged_steps": stats.commands_logged,
            "video_frames": None,
            "notes": notes_list,
            "extra": extra,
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


def real_run_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``so101-real-run`` (requires ``--i-am-at-the-robot``)."""
    parser = argparse.ArgumentParser(
        prog="so101-real-run",
        description=(
            "Move the physical SO-101 to the sourced home pose at low speed, or run the "
            "MJCF pick-and-place plan with --mode plan and a validated --joint-map."
        ),
    )
    parser.add_argument(
        "--i-am-at-the-robot",
        action="store_true",
        help="Required explicit confirmation before enabling motor commands.",
    )
    parser.add_argument(
        "--mode",
        choices=("home", "plan"),
        default="home",
        help=(
            "Execution mode (default: home). 'plan' requires a validated "
            "--joint-map JSON within residual tolerance."
        ),
    )
    parser.add_argument(
        "--joint-map",
        type=Path,
        default=None,
        help="Path to validated real-joint-map/1 JSON (required for --mode plan).",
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
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Control step dt in seconds (default: 1 / control.real_hz from conditions).",
    )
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
    parser.add_argument(
        "--success",
        choices=("true", "false", "pending"),
        default="pending",
        help="Human-observed task outcome (goal.real_success).",
    )
    parser.add_argument(
        "--video-basename",
        default=None,
        help="Optional rollout video filename archived in Hugging Face.",
    )
    parser.add_argument(
        "--note",
        action="append",
        dest="notes",
        default=None,
        help="Optional note to attach to metrics.notes (repeatable).",
    )
    args = parser.parse_args(argv)

    if not args.i_am_at_the_robot:
        print(
            "error: refusing to move physical SO-101 without --i-am-at-the-robot",
            file=sys.stderr,
        )
        return 2

    if args.mode == "plan":
        if args.joint_map is None:
            print(
                "error: refusing to run MJCF pick-and-place plan on physical SO-101: "
                "MJCF-to-LeRobot zero/sign correspondence is unverified; "
                "pass --joint-map <path> or use default --mode home",
                file=sys.stderr,
            )
            return 2
        try:
            validate_joint_map_for_hardware(
                args.joint_map,
                robot_id=args.robot_id,
                calibration_path=args.calibration,
            )
        except ValueError as error:
            print(
                f"error: refusing --mode plan: invalid joint map ({error})",
                file=sys.stderr,
            )
            return 2
        with RealBackend(
            port=args.port,
            robot_id=args.robot_id,
            calibration_path=args.calibration,
            conditions_path=args.conditions,
            dry_run=False,
            mode="plan",
            joint_map_path=args.joint_map,
            disable_torque_on_disconnect=args.release,
        ) as backend:
            record, record_path, commands_path = run_layout39_on_real_backend(
                backend,
                dt_s=args.dt,
                conditions_path=args.conditions,
                out_dir=args.out,
                move_home_first=True,
                home_duration_s=args.home_duration_s,
                success=_parse_success_flag(args.success),
                video_basename=args.video_basename,
                notes=args.notes,
            )
            stats = backend.safety_stats
        print("mode: plan")
        print(f"control_hz: {record['control_hz']:.1f}")
        print(f"commands_logged: {stats.commands_logged}")
        print(f"max_observed_step_delta_rad: {stats.max_observed_step_delta_rad:.6f}")
        print(f"joint_limit_clamps: {stats.joint_limit_clamps}")
        print(f"delta_limit_trips: {stats.delta_limit_trips}")
        if record_path is not None:
            print(f"run_record: {record_path}")
        if commands_path is not None:
            print(f"command_log: {commands_path}")
        return 0

    resolved_hz = (1.0 / args.dt) if args.dt is not None else None
    with RealBackend(
        port=args.port,
        robot_id=args.robot_id,
        calibration_path=args.calibration,
        conditions_path=args.conditions,
        dry_run=False,
        disable_torque_on_disconnect=args.release,
    ) as backend:
        record, record_path, commands_path = run_home_only_on_real_backend(
            backend,
            duration_s=args.home_duration_s,
            hz=resolved_hz,
            conditions_path=args.conditions,
            out_dir=args.out,
            success=_parse_success_flag(args.success),
            video_basename=args.video_basename,
            notes=args.notes,
        )
        stats = backend.safety_stats

    print(f"mode: {record['metrics']['extra']['mode']}")
    print(f"control_hz: {record['control_hz']:.1f}")
    print(f"commands_logged: {stats.commands_logged}")
    print(f"max_observed_step_delta_rad: {stats.max_observed_step_delta_rad:.6f}")
    print(f"joint_limit_clamps: {stats.joint_limit_clamps}")
    print(f"delta_limit_trips: {stats.delta_limit_trips}")
    print(
        "commanded_home_lerobot: "
        f"{json.dumps(record['metrics']['extra']['commanded_home_lerobot'])}"
    )
    print(f"readback_lerobot: {json.dumps(record['metrics']['extra']['readback_lerobot'])}")
    if record_path is not None:
        print(f"run_record: {record_path}")
    if commands_path is not None:
        print(f"command_log: {commands_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(dry_run_main())
