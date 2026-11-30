"""Measure and validate per-joint correspondence between LeRobot SO-101 and MJCF (Issue #42).

This module NEVER enables motor torque or sends motor commands.  When reading
from physical hardware, it immediately disables torque after connecting and only
calls ``get_observation()`` while the operator holds the arm in named reference
poses.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np

from ..backend import JOINT_NAMES
from ..eval.conditions import file_sha256
from ..kinematics import ARM_JOINT_NAMES
from .backend import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_PORT,
    GRIPPER_RANGE_RAD,
    LeRobotBusLike,
    load_and_validate_calibration,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_JOINT_MAP_DIR",
    "DEFAULT_REFERENCE_POSES",
    "JOINT_MAP_SCHEMA_VERSION",
    "MAX_ARM_SCALE_REL_ERROR",
    "MAX_JOINT_MAP_RESIDUAL_RAD",
    "ReferencePoseSpec",
    "build_lerobot_reader",
    "collect_pose_readings",
    "default_joint_map_output_path",
    "evaluate_joint_map_residuals",
    "fit_joint_map",
    "joint_map_main",
    "lerobot_to_mjcf",
    "load_and_validate_joint_map",
    "mjcf_to_lerobot",
    "validate_joint_map",
    "validate_joint_map_for_hardware",
    "write_joint_map",
]

#: Schema version for joint-map JSON files under ``results/real_joint_map/``.
JOINT_MAP_SCHEMA_VERSION: Final[str] = "real-joint-map/1"

#: Default directory for generated joint-map JSON files.
DEFAULT_JOINT_MAP_DIR: Final[Path] = Path("results/real_joint_map")

#: Maximum allowed per-joint fit residual (radians) for ``--mode plan`` on hardware.
#: 5 degrees accommodates human-held visual alignment while rejecting flipped signs
#: or gross calibration mismatches.
MAX_JOINT_MAP_RESIDUAL_RAD: Final[float] = math.radians(5.0)

#: Maximum allowed relative error between fitted slope and nominal unit scale.
MAX_ARM_SCALE_REL_ERROR: Final[float] = 0.15

_ARM_NOMINAL_SCALE_RAD_PER_DEG: Final[float] = math.pi / 180.0
_GRIPPER_NOMINAL_SCALE_RAD_PER_PCT: Final[float] = GRIPPER_RANGE_RAD / 100.0
_REFERENCE_ANGLE_RAD: Final[float] = math.radians(45.0)


@dataclass(frozen=True)
class ReferencePoseSpec:
    """Named reference pose in MJCF joint space for manual operator alignment."""

    name: str
    description: str
    mjcf_target_rad: dict[str, float]


def _make_pose_targets(**overrides: float) -> dict[str, float]:
    targets = {name: 0.0 for name in JOINT_NAMES}
    for name, value in overrides.items():
        if name not in targets:
            raise KeyError(f"unknown joint {name!r}")
        targets[name] = float(value)
    return targets


#: Default set of named reference poses covering MJCF home, each arm joint (+45 deg),
#: and gripper open (100% / GRIPPER_RANGE_RAD).
DEFAULT_REFERENCE_POSES: Final[tuple[ReferencePoseSpec, ...]] = (
    ReferencePoseSpec(
        name="mjcf_home",
        description=(
            "Hold arm straight up in MJCF zero pose (all arm joints 0 rad), gripper closed."
        ),
        mjcf_target_rad=_make_pose_targets(),
    ),
    ReferencePoseSpec(
        name="shoulder_pan_plus45",
        description=(
            "Rotate shoulder_pan +45 deg (+0.7854 rad) in MJCF positive direction; others 0."
        ),
        mjcf_target_rad=_make_pose_targets(shoulder_pan=_REFERENCE_ANGLE_RAD),
    ),
    ReferencePoseSpec(
        name="shoulder_lift_plus45",
        description=(
            "Pitch shoulder_lift +45 deg (+0.7854 rad) in MJCF positive direction; others 0."
        ),
        mjcf_target_rad=_make_pose_targets(shoulder_lift=_REFERENCE_ANGLE_RAD),
    ),
    ReferencePoseSpec(
        name="elbow_flex_plus45",
        description="Flex elbow_flex +45 deg (+0.7854 rad) in MJCF positive direction; others 0.",
        mjcf_target_rad=_make_pose_targets(elbow_flex=_REFERENCE_ANGLE_RAD),
    ),
    ReferencePoseSpec(
        name="wrist_flex_plus45",
        description="Flex wrist_flex +45 deg (+0.7854 rad) in MJCF positive direction; others 0.",
        mjcf_target_rad=_make_pose_targets(wrist_flex=_REFERENCE_ANGLE_RAD),
    ),
    ReferencePoseSpec(
        name="wrist_roll_plus45",
        description="Roll wrist_roll +45 deg (+0.7854 rad) in MJCF positive direction; others 0.",
        mjcf_target_rad=_make_pose_targets(wrist_roll=_REFERENCE_ANGLE_RAD),
    ),
    ReferencePoseSpec(
        name="gripper_open",
        description="Open gripper fully (100% / 1.7453 rad) with arm near MJCF zero pose.",
        mjcf_target_rad=_make_pose_targets(gripper=GRIPPER_RANGE_RAD),
    ),
)


def _nominal_scale_for_joint(joint_name: str) -> float:
    if joint_name == "gripper":
        return _GRIPPER_NOMINAL_SCALE_RAD_PER_PCT
    if joint_name in ARM_JOINT_NAMES:
        return _ARM_NOMINAL_SCALE_RAD_PER_DEG
    raise KeyError(f"unknown joint {joint_name!r}")


def _extract_reading(obs: Mapping[str, Any], joint_name: str) -> float:
    key = f"{joint_name}.pos" if f"{joint_name}.pos" in obs else joint_name
    if key not in obs:
        raise KeyError(f"observation is missing joint {joint_name!r}")
    val = float(obs[key])
    if not math.isfinite(val):
        raise ValueError(f"reading for {joint_name!r} must be finite, got {obs[key]!r}")
    return val


def _fit_single_joint(
    joint_name: str,
    readings: Sequence[float],
    targets_rad: Sequence[float],
    pose_names: Sequence[str],
) -> dict[str, Any]:
    if len(readings) < 2:
        raise ValueError(
            f"joint {joint_name!r} requires at least 2 pose samples, got {len(readings)}"
        )
    r = np.asarray(readings, dtype=np.float64)
    q = np.asarray(targets_rad, dtype=np.float64)

    r_centered = r - float(np.mean(r))
    denom = float(np.dot(r_centered, r_centered))
    if denom <= 1e-12:
        raise ValueError(
            f"joint {joint_name!r} readings have zero variance across poses; "
            "cannot identify sign and scale"
        )
    q_centered = q - float(np.mean(q))
    free_slope = float(np.dot(r_centered, q_centered) / denom)
    nominal_scale = _nominal_scale_for_joint(joint_name)
    fitted_scale = abs(free_slope)
    scale_ratio = fitted_scale / nominal_scale
    scale_check_passed = abs(scale_ratio - 1.0) <= MAX_ARM_SCALE_REL_ERROR

    best_sign = 1
    best_offset = 0.0
    best_residuals = np.zeros_like(q)
    best_sse = float("inf")
    for candidate_sign in (1, -1):
        scaled = candidate_sign * nominal_scale * r
        offset = float(np.mean(q - scaled))
        residuals = q - (scaled + offset)
        sse = float(np.dot(residuals, residuals))
        if sse < best_sse:
            best_sse = sse
            best_sign = candidate_sign
            best_offset = offset
            best_residuals = residuals

    max_abs_res = float(np.max(np.abs(best_residuals)))
    rms_res = float(np.sqrt(np.mean(best_residuals**2)))

    entry: dict[str, Any] = {
        "unit_in": "pct_0_100" if joint_name == "gripper" else "deg",
        "nominal_scale_rad_per_unit": nominal_scale,
        "fitted_scale_rad_per_unit": fitted_scale,
        "scale_ratio": scale_ratio,
        "scale_check_passed": scale_check_passed,
        "sign": best_sign,
        "offset_rad": best_offset,
        "max_abs_residual_rad": max_abs_res,
        "rms_residual_rad": rms_res,
        "residuals_rad": [float(x) for x in best_residuals],
        "pose_names": list(pose_names),
    }
    if joint_name == "gripper":
        closed_idx = int(np.argmin(q))
        open_idx = int(np.argmax(q))
        entry["closed_reading"] = float(r[closed_idx])
        entry["open_reading"] = float(r[open_idx])
        entry["mjcf_range_rad"] = [0.0, GRIPPER_RANGE_RAD]
    return entry


def fit_joint_map(
    poses: Sequence[Mapping[str, Any]],
    *,
    robot_id: str = "follower",
    calibration_path: str | Path | None = None,
    date_utc: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fit per-joint sign (+1/-1), offset (rad), and scale check from pose readings."""
    if len(poses) < 2:
        raise ValueError(f"at least 2 poses are required to fit a joint map, got {len(poses)}")

    normalized_poses: list[dict[str, Any]] = []
    for idx, pose in enumerate(poses):
        name = str(pose.get("name", f"pose_{idx}"))
        description = str(pose.get("description", ""))
        mjcf_target = pose.get("mjcf_target_rad")
        reading = pose.get("lerobot_reading")
        if not isinstance(mjcf_target, Mapping) or not isinstance(reading, Mapping):
            raise ValueError(
                f"pose {name!r} must include 'mjcf_target_rad' and 'lerobot_reading' mappings"
            )
        normalized_poses.append(
            {
                "name": name,
                "description": description,
                "mjcf_target_rad": {j: float(mjcf_target[j]) for j in JOINT_NAMES},
                "lerobot_reading": {
                    f"{j}.pos": _extract_reading(reading, j) for j in JOINT_NAMES
                },
                "num_samples": int(pose.get("num_samples", 1)),
            }
        )

    joints_out: dict[str, dict[str, Any]] = {}
    per_joint_max: dict[str, float] = {}
    for joint_name in JOINT_NAMES:
        readings = [_extract_reading(p["lerobot_reading"], joint_name) for p in normalized_poses]
        targets = [float(p["mjcf_target_rad"][joint_name]) for p in normalized_poses]
        pose_names = [str(p["name"]) for p in normalized_poses]
        fit_entry = _fit_single_joint(joint_name, readings, targets, pose_names)
        joints_out[joint_name] = fit_entry
        per_joint_max[joint_name] = float(fit_entry["max_abs_residual_rad"])

    overall_max = max(per_joint_max.values())
    all_scales_ok = all(bool(joints_out[j]["scale_check_passed"]) for j in JOINT_NAMES)
    within_tol = overall_max <= MAX_JOINT_MAP_RESIDUAL_RAD and all_scales_ok

    cal_sha: str | None = None
    cal_path_str: str | None = None
    if calibration_path is not None:
        cal_p = Path(calibration_path)
        cal_path_str = str(cal_p)
        if cal_p.is_file():
            cal_sha = file_sha256(cal_p)

    robot_cal_id = f"{robot_id}:{cal_sha[:12]}" if cal_sha is not None else robot_id
    timestamp = date_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema_version": JOINT_MAP_SCHEMA_VERSION,
        "date": timestamp,
        "robot_id": robot_id,
        "robot_calibration_id": robot_cal_id,
        "calibration_path": cal_path_str,
        "calibration_sha256": cal_sha,
        "dry_run": bool(dry_run),
        "tolerance_rad": MAX_JOINT_MAP_RESIDUAL_RAD,
        "scale_rel_tolerance": MAX_ARM_SCALE_REL_ERROR,
        "poses_used": normalized_poses,
        "joints": joints_out,
        "residuals": {
            "max_abs_residual_rad": overall_max,
            "per_joint_max_abs_rad": per_joint_max,
            "within_tolerance": within_tol,
        },
    }


def evaluate_joint_map_residuals(
    joint_map: Mapping[str, Any],
    poses: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Compute max absolute residual (rad) per joint for ``joint_map`` on ``poses``."""
    joints = joint_map.get("joints")
    if not isinstance(joints, Mapping):
        raise ValueError("joint_map must contain a 'joints' mapping")

    per_joint_max: dict[str, float] = {j: 0.0 for j in JOINT_NAMES}
    for pose in poses:
        target = pose["mjcf_target_rad"]
        reading = pose["lerobot_reading"]
        predicted = lerobot_to_mjcf(reading, joint_map)
        for j in JOINT_NAMES:
            err = abs(float(target[j]) - predicted[j])
            if err > per_joint_max[j]:
                per_joint_max[j] = err
    return per_joint_max


def _validate_joint_map_structure(data: Any) -> dict[str, Any]:
    """Validate schema, field types, and scale check of a joint-map dict (no tolerance gate)."""
    if not isinstance(data, Mapping):
        raise ValueError("joint map must be a JSON object")
    if data.get("schema_version") != JOINT_MAP_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported joint-map schema_version {data.get('schema_version')!r}; "
            f"expected {JOINT_MAP_SCHEMA_VERSION!r}"
        )
    for required in ("date", "robot_calibration_id", "poses_used", "joints", "residuals"):
        if required not in data:
            raise ValueError(f"joint map is missing required field {required!r}")

    if not isinstance(data["date"], str) or not data["date"]:
        raise ValueError("joint map 'date' must be a non-empty string")
    if not isinstance(data["robot_calibration_id"], str) or not data["robot_calibration_id"]:
        raise ValueError("joint map 'robot_calibration_id' must be a non-empty string")
    if not isinstance(data["poses_used"], list) or len(data["poses_used"]) < 2:
        raise ValueError("joint map 'poses_used' must contain at least 2 poses")

    joints = data["joints"]
    if not isinstance(joints, Mapping):
        raise ValueError("joint map 'joints' must be an object")

    for name in JOINT_NAMES:
        entry = joints.get(name)
        if not isinstance(entry, Mapping):
            raise ValueError(f"joint map is missing joint {name!r}")
        sign = entry.get("sign")
        if isinstance(sign, bool) or sign not in (1, -1):
            raise ValueError(f"joint {name!r} has invalid sign {sign!r}; expected 1 or -1")

        for numeric_key in (
            "offset_rad",
            "nominal_scale_rad_per_unit",
            "fitted_scale_rad_per_unit",
            "max_abs_residual_rad",
        ):
            val = entry.get(numeric_key)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"joint {name!r} field {numeric_key!r} must be finite")

        if float(entry["nominal_scale_rad_per_unit"]) <= 0:
            raise ValueError(f"joint {name!r} nominal_scale_rad_per_unit must be positive")
        if float(entry["fitted_scale_rad_per_unit"]) <= 0:
            raise ValueError(f"joint {name!r} fitted_scale_rad_per_unit must be positive")

        scale_ratio = float(entry["fitted_scale_rad_per_unit"]) / float(
            entry["nominal_scale_rad_per_unit"]
        )
        if abs(scale_ratio - 1.0) > MAX_ARM_SCALE_REL_ERROR or not entry.get(
            "scale_check_passed", False
        ):
            raise ValueError(
                f"joint {name!r} failed scale check (ratio={scale_ratio:.4f}, "
                f"max_rel_err={MAX_ARM_SCALE_REL_ERROR:.2f})"
            )

        if name == "gripper":
            for grip_key in ("closed_reading", "open_reading"):
                g_val = entry.get(grip_key)
                if (
                    isinstance(g_val, bool)
                    or not isinstance(g_val, (int, float))
                    or not math.isfinite(g_val)
                ):
                    raise ValueError(f"gripper field {grip_key!r} must be finite")

    residuals = data["residuals"]
    if not isinstance(residuals, Mapping):
        raise ValueError("joint map 'residuals' must be an object")
    stored_overall = residuals.get("max_abs_residual_rad")
    if (
        isinstance(stored_overall, bool)
        or not isinstance(stored_overall, (int, float))
        or not math.isfinite(stored_overall)
    ):
        raise ValueError(
            f"joint map max_abs_residual_rad {stored_overall!r} must be a finite number"
        )
    return dict(data)


def validate_joint_map(
    data: Any,
    *,
    tolerance_rad: float = MAX_JOINT_MAP_RESIDUAL_RAD,
) -> dict[str, Any]:
    """Validate schema, scale check, and per-joint residual tolerance of a joint-map dict.

    Residuals are recomputed from ``poses_used`` with
    :func:`evaluate_joint_map_residuals` and the per-joint / overall maxima emitted
    here gate the result; the stored ``max_abs_residual_rad`` /
    ``within_tolerance`` fields are not trusted on their own.
    """
    _validate_joint_map_structure(data)

    # Recompute per-joint residuals from the recorded poses; do not trust stored fields.
    recomputed = evaluate_joint_map_residuals(data, data["poses_used"])
    for name in JOINT_NAMES:
        res = float(recomputed[name])
        if res < 0 or res > tolerance_rad:
            raise ValueError(
                f"joint {name!r} residual {res:.4f} rad exceeds tolerance "
                f"{tolerance_rad:.4f} rad"
            )
    overall_max = max(float(res) for res in recomputed.values())
    if overall_max > tolerance_rad:
        raise ValueError(
            f"joint map max_abs_residual_rad {overall_max:.4f} exceeds tolerance "
            f"{tolerance_rad:.4f} rad"
        )
    if data["residuals"].get("within_tolerance") is not True:
        raise ValueError("joint map 'residuals.within_tolerance' must be true")

    return dict(data)


def validate_joint_map_for_hardware(
    path: str | Path,
    *,
    robot_id: str,
    calibration_path: str | Path,
    tolerance_rad: float = MAX_JOINT_MAP_RESIDUAL_RAD,
) -> dict[str, Any]:
    """Validate a joint map for live ``--mode plan`` use against the active calibration.

    Refuses maps whose ``robot_id`` or ``calibration_sha256`` do not match the
    active ``robot_id`` / ``file_sha256(calibration_path)``. A ``calibration_sha256``
    of ``null`` (e.g. a ``--dry-run`` map) is never usable on live hardware.
    """
    data = load_and_validate_joint_map(path, tolerance_rad=tolerance_rad)
    if data.get("dry_run") is True:
        raise ValueError(
            "joint map is marked dry_run (synthetic identity); "
            "a dry-run map cannot be used on live hardware"
        )
    cal_sha = file_sha256(calibration_path)
    map_robot_id = data.get("robot_id")
    map_cal_sha = data.get("calibration_sha256")
    if map_robot_id != robot_id:
        raise ValueError(
            f"joint map robot_id {map_robot_id!r} does not match active robot_id "
            f"{robot_id!r}"
        )
    if map_cal_sha is None:
        raise ValueError(
            "joint map calibration_sha256 is null (dry-run map); "
            "a map without a calibration SHA cannot be used on live hardware"
        )
    if map_cal_sha != cal_sha:
        raise ValueError(
            f"joint map calibration_sha256 {map_cal_sha!r} does not match "
            f"file_sha256({calibration_path}) {cal_sha!r}"
        )
    return data


def load_and_validate_joint_map(
    path: str | Path,
    *,
    tolerance_rad: float = MAX_JOINT_MAP_RESIDUAL_RAD,
) -> dict[str, Any]:
    """Load and validate a joint-map JSON file."""
    jm_path = Path(path)
    if not jm_path.is_file():
        raise ValueError(f"joint-map file not found at {jm_path}")
    try:
        raw = json.loads(jm_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid joint-map JSON {jm_path}: {error}") from error
    return validate_joint_map(raw, tolerance_rad=tolerance_rad)


def lerobot_to_mjcf(
    obs: Mapping[str, Any],
    joint_map: Mapping[str, Any],
) -> dict[str, float]:
    """Convert a LeRobot observation (deg / 0-100) to MJCF radians using ``joint_map``."""
    joints = joint_map["joints"]
    out: dict[str, float] = {}
    for name in JOINT_NAMES:
        raw = _extract_reading(obs, name)
        entry = joints[name]
        sign = int(entry["sign"])
        scale = float(entry["nominal_scale_rad_per_unit"])
        offset = float(entry["offset_rad"])
        out[name] = sign * scale * raw + offset
    return out


def mjcf_to_lerobot(
    targets_rad: Mapping[str, float],
    joint_map: Mapping[str, Any],
) -> dict[str, float]:
    """Convert MJCF radian targets to LeRobot units (deg / 0-100) using ``joint_map``."""
    joints = joint_map["joints"]
    action: dict[str, float] = {}
    for name, value in targets_rad.items():
        if name not in joints:
            raise KeyError(f"unknown joint {name!r}")
        entry = joints[name]
        sign = int(entry["sign"])
        scale = float(entry["nominal_scale_rad_per_unit"])
        offset = float(entry["offset_rad"])
        raw = (float(value) - offset) / (sign * scale)
        if name == "gripper":
            raw = min(100.0, max(0.0, raw))
        action[f"{name}.pos"] = raw
    return action


def _disable_torque_immediately(robot: LeRobotBusLike) -> None:
    bus = getattr(robot, "bus", None)
    if bus is not None and hasattr(bus, "disable_torque"):
        bus.disable_torque()
    elif hasattr(robot, "disable_torque"):
        robot.disable_torque()


def _disable_torque_and_disconnect_on_failure(robot: LeRobotBusLike) -> None:
    """Guardedly disable torque then disconnect, mirroring ``RealBackend`` failure cleanup."""
    try:
        _disable_torque_immediately(robot)
    except Exception as error:
        logger.warning("failed to disable motor torque after read-only session: %s", error)
    if getattr(robot, "is_connected", False):
        try:
            robot.disconnect()
        except Exception as error:
            logger.warning("failed to disconnect robot after read-only session: %s", error)


def build_lerobot_reader(
    *,
    port: str = DEFAULT_PORT,
    robot_id: str = "follower",
    calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
) -> LeRobotBusLike:
    """Construct ``SO101Follower`` for read-only joint sampling (torque disabled on connect)."""
    cal_path = Path(calibration_path)
    load_and_validate_calibration(cal_path)
    expected_cal_path = cal_path.parent / f"{robot_id}.json"
    if expected_cal_path != cal_path:
        raise ValueError(
            f"calibration path {cal_path} does not match "
            f"SO101Follower expected path {expected_cal_path} (robot_id={robot_id!r})"
        )
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as error:
        raise RuntimeError(
            "lerobot SO101Follower driver is not installed in this Python environment; "
            "run from ~/work/lerobot-hw/.venv or use --from-poses / --dry-run"
        ) from error
    cfg = SO101FollowerConfig(
        port=port,
        id=robot_id,
        calibration_dir=cal_path.parent,
        use_degrees=True,
        cameras={},
        disable_torque_on_disconnect=True,
    )
    return SO101Follower(cfg)


def _sample_averaged_reading(
    robot: LeRobotBusLike,
    *,
    samples: int,
) -> dict[str, float]:
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")
    accum = {name: 0.0 for name in JOINT_NAMES}
    for _ in range(samples):
        obs = robot.get_observation()
        for name in JOINT_NAMES:
            accum[name] += _extract_reading(obs, name)
    return {f"{name}.pos": accum[name] / samples for name in JOINT_NAMES}


def collect_pose_readings(
    robot: LeRobotBusLike,
    poses: Sequence[ReferencePoseSpec] = DEFAULT_REFERENCE_POSES,
    *,
    samples: int = 5,
    prompt_fn: Callable[[str], str] = input,
) -> list[dict[str, Any]]:
    """Read-only interactive capture of named poses with motor torque OFF.

    Never calls ``send_action`` or enables torque.
    """
    try:
        if not robot.is_connected:
            # SO101Follower.connect(calibrate=False) calls configure(), which enables torque.
            # Keep connect() inside try/finally so a failed connect still disables torque.
            robot.connect(calibrate=False)
        # Disable torque immediately before prompting the operator to move the arm.
        _disable_torque_immediately(robot)
        if not robot.is_calibrated:
            raise RuntimeError("SO-101 arm is not calibrated; run lerobot-calibrate first")
        captured: list[dict[str, Any]] = []
        for idx, pose in enumerate(poses, start=1):
            prompt = (
                f"[{idx}/{len(poses)}] {pose.name}: {pose.description}\n"
                "  Hold arm in pose (torque is OFF), then press Enter to sample "
                "('s' to skip, 'q' to abort): "
            )
            reply = prompt_fn(prompt).strip().lower()
            if reply == "q":
                raise RuntimeError("aborted by operator")
            if reply == "s":
                continue
            _disable_torque_immediately(robot)
            reading = _sample_averaged_reading(robot, samples=samples)
            captured.append(
                {
                    "name": pose.name,
                    "description": pose.description,
                    "mjcf_target_rad": dict(pose.mjcf_target_rad),
                    "lerobot_reading": reading,
                    "num_samples": samples,
                }
            )
        return captured
    finally:
        _disable_torque_and_disconnect_on_failure(robot)


def default_joint_map_output_path(
    out_dir: str | Path = DEFAULT_JOINT_MAP_DIR,
    *,
    robot_id: str = "follower",
    date_utc: str | None = None,
) -> Path:
    """Return a deterministic output path under ``results/real_joint_map/``."""
    stamp = (date_utc or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")).replace(":", "")
    return Path(out_dir) / f"joint_map_{robot_id}_{stamp}.json"


def write_joint_map(joint_map: Mapping[str, Any], out_path: str | Path) -> Path:
    """Validate structure and write ``joint_map`` JSON to ``out_path``.

    Out-of-tolerance maps are still persisted so a first measurement is not lost;
    only the ``--mode plan`` gate (:func:`validate_joint_map`) refuses them.
    """
    validated = _validate_joint_map_structure(joint_map)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(validated, indent=2) + "\n", encoding="utf-8")
    return dest


def joint_map_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``so101-real-joint-map`` (torque OFF, read-only)."""
    parser = argparse_parser()
    args = parser.parse_args(argv)

    if args.from_poses is not None:
        raw_poses = json.loads(Path(args.from_poses).read_text(encoding="utf-8"))
        if not isinstance(raw_poses, list):
            print("error: --from-poses JSON must be a list of pose objects", file=sys.stderr)
            return 2
        poses_data = raw_poses
        dry_run_poses = False
    elif args.dry_run:
        poses_data = [
            {
                "name": pose.name,
                "description": pose.description,
                "mjcf_target_rad": dict(pose.mjcf_target_rad),
                "lerobot_reading": {
                    f"{j}.pos": (
                        (pose.mjcf_target_rad[j] / _GRIPPER_NOMINAL_SCALE_RAD_PER_PCT)
                        if j == "gripper"
                        else math.degrees(pose.mjcf_target_rad[j])
                    )
                    for j in JOINT_NAMES
                },
                "num_samples": 1,
            }
            for pose in DEFAULT_REFERENCE_POSES
        ]
        dry_run_poses = True
    else:
        robot = build_lerobot_reader(
            port=args.port,
            robot_id=args.robot_id,
            calibration_path=args.calibration,
        )
        poses_data = collect_pose_readings(robot, samples=args.samples)
        dry_run_poses = False

    joint_map = fit_joint_map(
        poses_data,
        robot_id=args.robot_id,
        calibration_path=None if dry_run_poses else args.calibration,
        dry_run=dry_run_poses,
    )
    out_path = args.out_file or default_joint_map_output_path(args.out, robot_id=args.robot_id)
    write_joint_map(joint_map, out_path)

    print(f"schema_version: {joint_map['schema_version']}")
    print(f"robot_calibration_id: {joint_map['robot_calibration_id']}")
    print(f"max_abs_residual_rad: {joint_map['residuals']['max_abs_residual_rad']:.6f}")
    print(f"within_tolerance: {joint_map['residuals']['within_tolerance']}")
    print(f"joint_map: {out_path}")
    return 0


def argparse_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="so101-real-joint-map",
        description=(
            "Measure per-joint correspondence between LeRobot SO101Follower readings "
            "and MJCF joint angles with motor torque OFF (never sends motor commands)."
        ),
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
        "--out",
        type=Path,
        default=DEFAULT_JOINT_MAP_DIR,
        help="Output directory for joint-map JSON (default: results/real_joint_map).",
    )
    parser.add_argument(
        "--out-file",
        type=Path,
        default=None,
        help="Optional explicit output JSON file path (overrides --out naming).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of read-only observation samples averaged per pose (default: 5).",
    )
    parser.add_argument(
        "--from-poses",
        type=Path,
        default=None,
        help="Fit joint map from a pre-recorded poses JSON file without connecting to hardware.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate a synthetic nominal joint map without connecting to hardware.",
    )
    return parser
