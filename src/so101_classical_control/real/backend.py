"""Physical SO-101 robot backend using the LeRobot ``so101_follower`` driver.

Safety is enforced in code on every command:
1. Calibration is verified before connecting or running (refuses to start if
   the calibration file is missing or incomplete; never triggers interactive
   motor calibration).
2. Every commanded joint target is clamped to :data:`REAL_JOINT_LIMITS_RAD`,
   derived from the vendored ``so101.xml`` ``jnt_range`` minus a safety margin.
3. Per-step joint change is rate-limited to :data:`MAX_STEP_DELTA_RAD` relative
   to the previous commanded target (or current measured position on the first
   command).
4. ``dry_run=True`` logs every command that would be sent, advances simulated
   time without sleeping, and never opens the motor bus for writing.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from ..backend import JOINT_NAMES, RobotBackend
from ..eval.conditions import DEFAULT_CONDITIONS_PATH, load_conditions, lookup
from ..kinematics import ARM_JOINT_NAMES

logger = logging.getLogger(__name__)

__all__ = [
    "CommandLogEntry",
    "DEFAULT_CALIBRATION_PATH",
    "DEFAULT_PORT",
    "GRIPPER_RANGE_RAD",
    "JointLimitSpec",
    "MAX_STEP_DELTA_RAD",
    "REAL_JOINT_LIMITS_RAD",
    "REAL_JOINT_LIMIT_SPECS",
    "REAL_LIMIT_MARGIN_RAD",
    "RealBackend",
    "SafetyStats",
    "lerobot_to_radians",
    "load_and_validate_calibration",
    "radians_to_lerobot",
    "real_home_pose_rad",
]

#: Default serial port recorded in ``lerobot-hw/scripts/real_common.py``.
DEFAULT_PORT: Final[str] = "/dev/tty.usbmodem5B8E1163071"

#: Default LeRobot calibration file path for ``SO101Follower`` (``name = "so_follower"``).
DEFAULT_CALIBRATION_PATH: Final[Path] = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "lerobot"
    / "calibration"
    / "robots"
    / "so_follower"
    / "follower.json"
)

#: Full-open gripper angle in radians from ``robotstudio_so101/so101.xml`` line 229
#: (``range="-0.174533 1.7453292"``; ``0 rad`` is closed, ``1.7453292 rad`` is 100%).
GRIPPER_RANGE_RAD: Final[float] = 1.7453292

#: Safety margin subtracted from MJCF ``jnt_range`` on the physical arm
#: (保留: conservative 0.05 rad ≈ 2.86 deg inset, pending real-robot verification in Issue #42).
REAL_LIMIT_MARGIN_RAD: Final[float] = 0.05

#: Maximum per-step joint change in radians.
#: Source: ``lerobot-hw/scripts/real_common.py`` (``--max-relative-target 5.0`` deg);
#: 保留 for classical-control real-robot verification in Issue #42.
#: Note: the in-process limiter in :meth:`RealBackend.command_joint_targets` caps
#: step delta against the *last commanded* target (``_last_commanded``), whereas
#: ``lerobot==0.6.1`` ``SO101FollowerConfig(max_relative_target=5.0)`` clips
#: against the *measured* position on the live hardware path.
MAX_STEP_DELTA_RAD: Final[float] = math.radians(5.0)

#: Default control loop rate in Hz for physical SO-101 motion (``control.real_hz``).
DEFAULT_CONTROL_HZ: Final[float] = 30.0


@dataclass(frozen=True)
class JointLimitSpec:
    """Sourced joint-limit specification for one SO-101 joint."""

    mjcf_low_rad: float
    mjcf_high_rad: float
    margin_low_rad: float
    margin_high_rad: float
    source: str

    @property
    def low_rad(self) -> float:
        return self.mjcf_low_rad + self.margin_low_rad

    @property
    def high_rad(self) -> float:
        return self.mjcf_high_rad - self.margin_high_rad


#: Single sourced joint-limit table for the physical SO-101.
#: MJCF ranges come from ``src/so101_classical_control/sim/assets/robotstudio_so101/so101.xml``
#: (mujoco_menagerie commit ``370c43965323c0944b433b202aac5058b5f907a9``).
#: For ``gripper``, LeRobot ``MotorNormMode.RANGE_0_100`` maps ``[0, 100]`` to
#: ``[0.0, GRIPPER_RANGE_RAD]`` so negative radians cannot be commanded.
REAL_JOINT_LIMIT_SPECS: Final[dict[str, JointLimitSpec]] = {
    "shoulder_pan": JointLimitSpec(
        mjcf_low_rad=-1.91986,
        mjcf_high_rad=1.91986,
        margin_low_rad=REAL_LIMIT_MARGIN_RAD,
        margin_high_rad=REAL_LIMIT_MARGIN_RAD,
        source="robotstudio_so101/so101.xml:104 range='-1.91986 1.91986' minus 0.05 rad (保留)",
    ),
    "shoulder_lift": JointLimitSpec(
        mjcf_low_rad=-1.7453293,
        mjcf_high_rad=1.7453293,
        margin_low_rad=REAL_LIMIT_MARGIN_RAD,
        margin_high_rad=REAL_LIMIT_MARGIN_RAD,
        source="robotstudio_so101/so101.xml:121 range='-1.7453293 1.7453293' minus 0.05 rad (保留)",
    ),
    "elbow_flex": JointLimitSpec(
        mjcf_low_rad=-1.69,
        mjcf_high_rad=1.69,
        margin_low_rad=REAL_LIMIT_MARGIN_RAD,
        margin_high_rad=REAL_LIMIT_MARGIN_RAD,
        source="robotstudio_so101/so101.xml:136 range='-1.69 1.69' minus 0.05 rad (保留)",
    ),
    "wrist_flex": JointLimitSpec(
        mjcf_low_rad=-1.658063,
        mjcf_high_rad=1.658063,
        margin_low_rad=REAL_LIMIT_MARGIN_RAD,
        margin_high_rad=REAL_LIMIT_MARGIN_RAD,
        source="robotstudio_so101/so101.xml:153 range='-1.658063 1.658063' minus 0.05 rad (保留)",
    ),
    "wrist_roll": JointLimitSpec(
        mjcf_low_rad=-2.7438473,
        mjcf_high_rad=2.8412063,
        margin_low_rad=REAL_LIMIT_MARGIN_RAD,
        margin_high_rad=REAL_LIMIT_MARGIN_RAD,
        source="robotstudio_so101/so101.xml:167 range='-2.7438473 2.8412063' minus 0.05 rad (保留)",
    ),
    "gripper": JointLimitSpec(
        mjcf_low_rad=-0.174533,
        mjcf_high_rad=1.7453292,
        margin_low_rad=0.174533,  # clamps lower bound to 0.0 rad (LeRobot RANGE_0_100 closed=0)
        margin_high_rad=REAL_LIMIT_MARGIN_RAD,
        source=(
            "robotstudio_so101/so101.xml:229 range='-0.174533 1.7453292'; "
            "[0.0, 1.6953292] rad (保留)"
        ),
    ),
}

REAL_JOINT_LIMITS_RAD: Final[dict[str, tuple[float, float]]] = {
    name: (spec.low_rad, spec.high_rad) for name, spec in REAL_JOINT_LIMIT_SPECS.items()
}


class LeRobotBusLike(Protocol):
    """Minimal subset of LeRobot ``SO101Follower`` used by :class:`RealBackend`."""

    @property
    def is_connected(self) -> bool: ...

    @property
    def is_calibrated(self) -> bool: ...

    def connect(self, calibrate: bool = True) -> None: ...

    def get_observation(self) -> dict[str, Any]: ...

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]: ...

    def disconnect(self) -> None: ...


@dataclass(frozen=True)
class CommandLogEntry:
    """One logged joint command (raw target, clamped/rate-limited target, and flags)."""

    step_index: int
    time_s: float
    raw_targets_rad: dict[str, float]
    safe_targets_rad: dict[str, float]
    clamped_joints: tuple[str, ...]
    delta_tripped_joints: tuple[str, ...]
    max_step_delta_rad: float


@dataclass(frozen=True)
class SafetyStats:
    """Summary of safety interventions during a :class:`RealBackend` session."""

    commands_logged: int
    joint_limit_clamps: int
    delta_limit_trips: int
    max_observed_step_delta_rad: float


def load_and_validate_calibration(path: str | Path) -> dict[str, Any]:
    """Load a LeRobot calibration JSON and verify all 6 SO-101 joints are present."""
    cal_path = Path(path)
    if not cal_path.is_file():
        raise RuntimeError(
            f"SO-101 calibration file not found at {cal_path}; run lerobot-calibrate first"
        )
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid SO-101 calibration file {cal_path}: {error}") from error
    if not isinstance(data, dict):
        raise RuntimeError(f"calibration file {cal_path} must contain a JSON object")
    required_keys = {"id", "homing_offset", "range_min", "range_max"}
    for name in JOINT_NAMES:
        entry = data.get(name)
        if not isinstance(entry, dict) or not required_keys.issubset(entry):
            raise RuntimeError(
                f"calibration file {cal_path} is missing required fields for joint {name!r}"
            )
    return data


def radians_to_lerobot(targets_rad: Mapping[str, float]) -> dict[str, float]:
    """Convert radians to LeRobot ``SO101Follower`` units (deg for arm, 0-100 for gripper)."""
    action: dict[str, float] = {}
    for name, value in targets_rad.items():
        val = float(value)
        if name == "gripper":
            pos = (val / GRIPPER_RANGE_RAD) * 100.0
            action["gripper.pos"] = min(100.0, max(0.0, pos))
        elif name in ARM_JOINT_NAMES:
            action[f"{name}.pos"] = math.degrees(val)
        else:
            raise KeyError(f"unknown joint {name!r}")
    return action


def lerobot_to_radians(obs: Mapping[str, Any]) -> dict[str, float]:
    """Convert LeRobot ``SO101Follower`` observation values (deg / 0-100) to radians."""
    positions: dict[str, float] = {}
    for name in JOINT_NAMES:
        key = f"{name}.pos" if f"{name}.pos" in obs else name
        if key not in obs:
            raise KeyError(f"observation is missing joint {name!r}")
        raw = float(obs[key])
        if name == "gripper":
            positions[name] = (raw / 100.0) * GRIPPER_RANGE_RAD
        else:
            positions[name] = math.radians(raw)
    return positions


def real_home_pose_rad(conditions_path: str | Path = DEFAULT_CONDITIONS_PATH) -> dict[str, float]:
    """Return the sourced physical home pose in radians from ``layout39_conditions.json``."""
    conditions = load_conditions(conditions_path)
    values = lookup(conditions, "initial_pose.real_commanded_home.values")
    return lerobot_to_radians(values)


class RealBackend(RobotBackend):
    """Robot backend for the physical SO-101 arm via LeRobot ``SO101Follower``."""

    def __init__(
        self,
        *,
        port: str = DEFAULT_PORT,
        robot_id: str = "follower",
        calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
        conditions_path: str | Path = DEFAULT_CONDITIONS_PATH,
        dry_run: bool = True,
        mode: str = "home",
        joint_map_path: str | Path | None = None,
        max_step_delta_rad: float = MAX_STEP_DELTA_RAD,
        joint_limits: Mapping[str, tuple[float, float]] | None = None,
        disable_torque_on_disconnect: bool = True,
        robot: LeRobotBusLike | None = None,
    ) -> None:
        if mode not in ("home", "plan"):
            raise ValueError(f"mode must be 'home' or 'plan', got {mode!r}")
        if not math.isfinite(max_step_delta_rad) or max_step_delta_rad <= 0:
            raise ValueError(
                f"max_step_delta_rad must be positive and finite, got {max_step_delta_rad!r}"
            )
        self._port = port
        self._robot_id = robot_id
        self._calibration_path = Path(calibration_path)
        self._conditions_path = Path(conditions_path)
        self._dry_run = dry_run
        self._mode = mode
        self._joint_map_path = Path(joint_map_path) if joint_map_path is not None else None
        self._joint_map: dict[str, Any] | None = None
        if self._joint_map_path is not None:
            from .joint_map import load_and_validate_joint_map

            self._joint_map = load_and_validate_joint_map(self._joint_map_path)
        if self._mode == "plan" and not self._dry_run and self._joint_map is None:
            raise ValueError(
                "refusing RealBackend mode='plan' on live hardware without a validated "
                "joint_map_path (Issue #42)"
            )
        if self._mode == "plan" and not self._dry_run:
            # A live plan map must be bound to this robot id and calibration file.
            from .joint_map import validate_joint_map_for_hardware

            validate_joint_map_for_hardware(
                self._joint_map_path,
                robot_id=self._robot_id,
                calibration_path=self._calibration_path,
            )
        self._max_step_delta_rad = float(max_step_delta_rad)
        self._joint_limits = (
            dict(joint_limits) if joint_limits is not None else dict(REAL_JOINT_LIMITS_RAD)
        )
        self._disable_torque_on_disconnect = disable_torque_on_disconnect
        self._robot: LeRobotBusLike | None = robot
        self._owns_robot = robot is None

        self._connected = False
        self._closed = False
        self._time_s = 0.0
        self._start_monotonic: float | None = None
        if self._joint_map is not None:
            from .joint_map import lerobot_to_mjcf

            recorded_home = lookup(
                load_conditions(self._conditions_path), "initial_pose.real_commanded_home.values"
            )
            self._home_pose = self._clamp_mapping(lerobot_to_mjcf(recorded_home, self._joint_map))
        else:
            self._home_pose = self._clamp_mapping(real_home_pose_rad(self._conditions_path))
        self._dry_state: dict[str, float] = dict(self._home_pose)
        self._last_commanded: dict[str, float] | None = None

        self._command_log: list[CommandLogEntry] = []
        self._joint_limit_clamps = 0
        self._delta_limit_trips = 0
        self._max_observed_step_delta_rad = 0.0

    @property
    def dry_run(self) -> bool:
        return self._dry_run

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def joint_map_path(self) -> Path | None:
        return self._joint_map_path

    @property
    def robot_id(self) -> str:
        return self._robot_id

    @property
    def joint_map(self) -> dict[str, Any] | None:
        return dict(self._joint_map) if self._joint_map is not None else None

    @property
    def calibration_path(self) -> Path:
        return self._calibration_path

    @property
    def joint_limits(self) -> dict[str, tuple[float, float]]:
        return dict(self._joint_limits)

    @property
    def command_log(self) -> tuple[CommandLogEntry, ...]:
        return tuple(self._command_log)

    @property
    def safety_stats(self) -> SafetyStats:
        return SafetyStats(
            commands_logged=len(self._command_log),
            joint_limit_clamps=self._joint_limit_clamps,
            delta_limit_trips=self._delta_limit_trips,
            max_observed_step_delta_rad=self._max_observed_step_delta_rad,
        )

    def home_pose(self) -> dict[str, float]:
        """Return the physical recording-start home pose in radians."""
        return dict(self._home_pose)

    def connect(self) -> None:
        """Validate calibration and, when not in dry-run, connect to ``SO101Follower``."""
        self._ensure_open()
        if self._connected:
            return
        load_and_validate_calibration(self._calibration_path)

        if self._dry_run:
            # Never open the motor bus for writing in dry-run mode.
            if self._robot is not None and not self._robot.is_calibrated:
                raise RuntimeError("SO-101 arm is not calibrated; run lerobot-calibrate first")
            self._connected = True
            self._start_monotonic = time.monotonic()
            return

        if self._robot is None:
            self._robot = self._build_lerobot_follower()
        try:
            if not self._robot.is_connected:
                self._robot.connect(calibrate=False)
            if not self._robot.is_calibrated:
                raise RuntimeError("SO-101 arm is not calibrated; run lerobot-calibrate first")
        except BaseException:
            # SO101Follower.connect(calibrate=False) runs configure(), which re-enables
            # torque. Always disable torque on a failed connect regardless of --release.
            self._disable_torque_and_disconnect_on_failure(self._robot)
            raise
        self._connected = True
        self._start_monotonic = time.monotonic()

    def _disable_torque_and_disconnect_on_failure(self, robot: LeRobotBusLike) -> None:
        bus = getattr(robot, "bus", None)
        if bus is not None and hasattr(bus, "disable_torque"):
            try:
                bus.disable_torque()
            except Exception as error:
                logger.warning("failed to disable motor torque after connect failure: %s", error)
        elif hasattr(robot, "disable_torque"):
            try:
                robot.disable_torque()
            except Exception as error:
                logger.warning("failed to disable motor torque after connect failure: %s", error)
        if robot.is_connected:
            try:
                robot.disconnect()
            except Exception as error:
                logger.warning("failed to disconnect robot after connect failure: %s", error)

    def _build_lerobot_follower(self) -> LeRobotBusLike:
        expected_cal_path = self._calibration_path.parent / f"{self._robot_id}.json"
        if expected_cal_path != self._calibration_path:
            raise ValueError(
                f"calibration path {self._calibration_path} does not match "
                f"SO101Follower expected path {expected_cal_path} (robot_id={self._robot_id!r})"
            )
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as error:
            raise RuntimeError(
                "lerobot SO101Follower driver is not installed in this Python environment; "
                "run from ~/work/lerobot-hw/.venv or use --dry-run"
            ) from error
        cfg = SO101FollowerConfig(
            port=self._port,
            id=self._robot_id,
            calibration_dir=self._calibration_path.parent,
            use_degrees=True,
            cameras={},
            max_relative_target=math.degrees(self._max_step_delta_rad),
            disable_torque_on_disconnect=self._disable_torque_on_disconnect,
        )
        return SO101Follower(cfg)

    @property
    def time_s(self) -> float:
        self._ensure_open()
        self._ensure_connected()
        if self._dry_run or self._start_monotonic is None:
            return float(self._time_s)
        return float(time.monotonic() - self._start_monotonic)

    def read_joint_positions(self) -> dict[str, float]:
        self._ensure_open()
        self._ensure_connected()
        if self._dry_run and self._robot is None:
            return dict(self._dry_state)
        assert self._robot is not None
        obs = self._robot.get_observation()
        if self._joint_map is not None:
            from .joint_map import lerobot_to_mjcf

            return lerobot_to_mjcf(obs, self._joint_map)
        return lerobot_to_radians(obs)

    def command_joint_targets(self, targets: Mapping[str, float]) -> None:
        self._ensure_open()
        self._ensure_connected()
        if not targets:
            return

        # Validate all keys and finiteness before modifying state or writing to bus.
        validated: dict[str, float] = {}
        for name, value in targets.items():
            if name not in self._joint_limits:
                raise KeyError(
                    f"unknown joint {name!r}; expected one of {', '.join(JOINT_NAMES)}"
                )
            val = float(value)
            if not math.isfinite(val):
                raise ValueError(f"target for {name!r} must be finite, got {value!r}")
            validated[name] = val

        ref = (
            self._last_commanded
            if self._last_commanded is not None
            else self.read_joint_positions()
        )
        safe: dict[str, float] = dict(ref)
        clamped_joints: list[str] = []
        delta_tripped_joints: list[str] = []
        step_max_delta = 0.0

        for name, raw_val in validated.items():
            low, high = self._joint_limits[name]
            clamped = min(high, max(low, raw_val))
            if clamped != raw_val:
                clamped_joints.append(name)
                self._joint_limit_clamps += 1

            delta = clamped - ref[name]
            if abs(delta) > self._max_step_delta_rad:
                delta_tripped_joints.append(name)
                self._delta_limit_trips += 1
                limited = ref[name] + math.copysign(self._max_step_delta_rad, delta)
                # Re-clamp in case floating-point arithmetic nudged a boundary.
                limited = min(high, max(low, limited))
            else:
                limited = clamped

            actual_delta = abs(limited - ref[name])
            step_max_delta = max(step_max_delta, actual_delta)
            self._max_observed_step_delta_rad = max(self._max_observed_step_delta_rad, actual_delta)
            safe[name] = limited

        self._last_commanded = dict(safe)
        entry = CommandLogEntry(
            step_index=len(self._command_log),
            time_s=self.time_s,
            raw_targets_rad=dict(validated),
            safe_targets_rad={name: safe[name] for name in validated},
            clamped_joints=tuple(clamped_joints),
            delta_tripped_joints=tuple(delta_tripped_joints),
            max_step_delta_rad=step_max_delta,
        )
        self._command_log.append(entry)

        if clamped_joints:
            logger.warning("clamped joints %s at step %d", clamped_joints, entry.step_index)
        if delta_tripped_joints:
            logger.warning(
                "per-step delta limit (%.4f rad) tripped on %s at step %d",
                self._max_step_delta_rad,
                delta_tripped_joints,
                entry.step_index,
            )

        if self._dry_run:
            self._dry_state.update(safe)
            return

        assert self._robot is not None
        targets_to_send = {name: safe[name] for name in validated}
        if self._joint_map is not None:
            from .joint_map import mjcf_to_lerobot

            self._robot.send_action(mjcf_to_lerobot(targets_to_send, self._joint_map))
        else:
            self._robot.send_action(radians_to_lerobot(targets_to_send))

    def move_to_home(
        self, *, duration_s: float = 4.0, hz: float = DEFAULT_CONTROL_HZ
    ) -> None:
        """Smoothly interpolate from the current pose to :meth:`home_pose` at low speed."""
        self._ensure_open()
        self._ensure_connected()
        if duration_s <= 0 or hz <= 0:
            raise ValueError("duration_s and hz must be positive")
        start = self.read_joint_positions()
        target = self.home_pose()
        n_steps = max(1, int(round(duration_s * hz)))
        dt = 1.0 / hz
        for step_idx in range(1, n_steps + 1):
            t = step_idx / n_steps
            smooth = t * t * (3.0 - 2.0 * t)
            interp = {
                name: start[name] + (target[name] - start[name]) * smooth
                for name in JOINT_NAMES
            }
            self.command_joint_targets(interp)
            self.step(dt)

    def get_camera_image(self, camera: str) -> np.ndarray:
        self._ensure_open()
        raise NotImplementedError("camera capture is not wired into RealBackend yet")

    def get_camera_pose(self, camera: str) -> np.ndarray:
        self._ensure_open()
        raise NotImplementedError("real camera-to-base pose is not wired into RealBackend yet")

    def get_site_pose(self, site: str) -> np.ndarray:
        self._ensure_open()
        raise NotImplementedError("site poses are not wired into RealBackend yet")

    def step(self, duration_s: float) -> None:
        self._ensure_open()
        self._ensure_connected()
        duration_s = float(duration_s)
        if not math.isfinite(duration_s):
            raise ValueError(f"duration_s must be finite, got {duration_s!r}")
        if duration_s < 0:
            raise ValueError(f"duration_s must be non-negative, got {duration_s!r}")
        if duration_s == 0:
            return
        self._time_s += duration_s
        if not self._dry_run:
            time.sleep(duration_s)

    def close(self) -> None:
        if self._closed:
            return
        if self._robot is not None and not self._dry_run and self._robot.is_connected:
            self._robot.disconnect()
        self._connected = False
        self._closed = True

    def _clamp_mapping(self, values: Mapping[str, float]) -> dict[str, float]:
        return {
            name: min(self._joint_limits[name][1], max(self._joint_limits[name][0], float(val)))
            for name, val in values.items()
        }

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RealBackend has been closed")

    def _ensure_connected(self) -> None:
        if not self._connected:
            self.connect()
