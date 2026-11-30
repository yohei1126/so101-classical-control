"""Classical motion and grasp planning for the SO-101 sponge-to-paper task."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from ..backend import JOINT_NAMES
from ..eval.preflight import SOFT_LIMIT_INSET_RAD
from ..goals import GRASP_PINCH_OFFSET, GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD
from ..kinematics import ARM_JOINT_NAMES, forward_kinematics, space_jacobian

__all__ = [
    "ApproachIKResult",
    "JointTrajectory",
    "plan_pick_and_place_trajectory",
    "solve_approach_ik",
]

_APPROACH_TILT_MIN_RAD: Final[float] = math.radians(15.0)
_APPROACH_TILT_MAX_RAD: Final[float] = math.radians(65.0)
_APPROACH_TILT_R_MIN_M: Final[float] = 0.28
_APPROACH_TILT_R_MAX_M: Final[float] = 0.45
# Extended-reach grasp constants (保留: tuned in MuJoCo for the Applied2
# 2026-11-29 6.5 cm sponge at r = 0.435 m; pending real-robot verification in
# Issue #42): negative wrist_roll keeps camera_mount above the gripper clear
# of the desk, and +0.035 m Y straddles the 6.5 cm sponge.
_WRIST_ROLL_ALIGN_RAD: Final[float] = -1.57
_FIXED_JAW_Y_OFFSET_M: Final[float] = 0.035
_GRASP_Z_OFFSET_M: Final[float] = -0.005
_PLACE_Y_OFFSET_M: Final[float] = 0.020
_PLACE_Z_OFFSET_M: Final[float] = 0.030
_PREGRASP_CLEARANCE_M: Final[float] = 0.060
_LIFT_CLEARANCE_M: Final[float] = 0.080


@dataclass(frozen=True)
class ApproachIKResult:
    """Result of 5-DoF position + approach-axis damped least-squares IK."""

    joint_angles: np.ndarray
    success: bool
    position_error_m: float
    direction_error: float


@dataclass(frozen=True)
class JointTrajectory:
    """Time-parameterized joint-space trajectory ready for execution and preflight."""

    timestamps_s: np.ndarray
    positions_rad: dict[str, np.ndarray]
    phases: tuple[str, ...]

    @property
    def n_steps(self) -> int:
        return int(len(self.timestamps_s))

    def step_targets(self, step: int) -> dict[str, float]:
        """Return the joint target mapping at ``step``."""
        return {name: float(self.positions_rad[name][step]) for name in JOINT_NAMES}


def _tilted_radial_approach(
    position: np.ndarray, tilt_rad: float | None = None
) -> np.ndarray:
    """Return a downward unit approach vector tilted radially from ``-Z``.

    When ``tilt_rad`` is ``None``, scales smoothly from 15 deg near the base
    (``r <= 0.28 m``) up to 65 deg at extended reach (``r >= 0.45 m``) so the
    5-DoF arm stays within its kinematic envelope across the ``layout39`` desk.
    """
    radius = math.hypot(float(position[0]), float(position[1]))
    if tilt_rad is None:
        frac = (radius - _APPROACH_TILT_R_MIN_M) / (
            _APPROACH_TILT_R_MAX_M - _APPROACH_TILT_R_MIN_M
        )
        frac = min(max(frac, 0.0), 1.0)
        tilt_rad = _APPROACH_TILT_MIN_RAD + frac * (
            _APPROACH_TILT_MAX_RAD - _APPROACH_TILT_MIN_RAD
        )
    yaw = math.atan2(float(position[1]), float(position[0]))
    return np.array(
        [
            math.sin(tilt_rad) * math.cos(yaw),
            math.sin(tilt_rad) * math.sin(yaw),
            -math.cos(tilt_rad),
        ],
        dtype=np.float64,
    )


def solve_approach_ik(
    target_pinch_m: Sequence[float] | np.ndarray,
    finger_dir: Sequence[float] | np.ndarray,
    q0: Sequence[float] | np.ndarray,
    joint_limits: Sequence[tuple[float, float]],
    *,
    inset_rad: float = SOFT_LIMIT_INSET_RAD,
    w_dir: float = 0.02,
    damping: float = 1e-5,
    max_iterations: int = 300,
    pos_tol_m: float = 1e-3,
    dir_tol: float = 5e-2,
) -> ApproachIKResult:
    """Solve 5-DoF IK for pinch position and gripper finger axis within inset joint limits."""
    target = np.asarray(target_pinch_m, dtype=np.float64)
    direction = np.asarray(finger_dir, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    lows = np.array([low + inset_rad for low, _ in joint_limits], dtype=np.float64)
    highs = np.array([high - inset_rad for _, high in joint_limits], dtype=np.float64)
    q = np.clip(np.asarray(q0, dtype=np.float64).copy(), lows, highs)

    for _ in range(max_iterations):
        transform = forward_kinematics(q)
        rotation = transform[:3, :3]
        p_pinch = transform[:3, 3] + rotation @ GRASP_PINCH_OFFSET
        finger = rotation[:, 0]
        e_pos = target - p_pinch
        e_dir = direction - finger
        pos_err = float(np.linalg.norm(e_pos))
        dir_err = float(np.linalg.norm(e_dir))
        if pos_err < pos_tol_m and dir_err < dir_tol:
            return ApproachIKResult(q, True, pos_err, dir_err)

        j_space = space_jacobian(q)
        j_omega = j_space[:3, :]
        j_pos = j_space[3:, :] + np.cross(j_omega.T, p_pinch).T
        j_dir = w_dir * np.cross(j_omega.T, finger).T
        jacobian = np.vstack([j_pos, j_dir])
        err = np.concatenate([e_pos, w_dir * e_dir])
        dq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), err)
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.2:
            dq *= 0.2 / step_norm
        q = np.clip(q + dq, lows, highs)

    transform = forward_kinematics(q)
    rotation = transform[:3, :3]
    p_pinch = transform[:3, 3] + rotation @ GRASP_PINCH_OFFSET
    finger = rotation[:, 0]
    pos_err = float(np.linalg.norm(target - p_pinch))
    dir_err = float(np.linalg.norm(direction - finger))
    return ApproachIKResult(q, pos_err < pos_tol_m and dir_err < dir_tol, pos_err, dir_err)


def _cubic_segment(
    q_start: np.ndarray,
    q_end: np.ndarray,
    duration_s: float,
    dt_s: float,
) -> np.ndarray:
    """Return a rest-to-rest cubic interpolation from ``q_start`` to ``q_end``."""
    steps = max(2, int(round(duration_s / dt_s)))
    s = np.linspace(0.0, 1.0, steps + 1)[1:]
    blend = (3.0 * s**2 - 2.0 * s**3)[:, None]
    return q_start[None, :] + blend * (q_end - q_start)[None, :]


def plan_pick_and_place_trajectory(
    sponge_pose: np.ndarray,
    paper_pose: np.ndarray,
    q0_joints: Mapping[str, float],
    joint_limits: Mapping[str, tuple[float, float]],
    *,
    dt_s: float = 0.02,
    jaw_y_offset_m: float = _FIXED_JAW_Y_OFFSET_M,
) -> JointTrajectory:
    """Plan a full cubic-blended pick-and-place trajectory in joint space.

    Raises
    ------
    RuntimeError
        If any grasp, lift, or place waypoint fails 5-DoF approach IK convergence.
    """
    arm_limits = [joint_limits[name] for name in ARM_JOINT_NAMES]
    q_init_full = np.array([float(q0_joints[name]) for name in JOINT_NAMES], dtype=np.float64)
    sponge_pos = np.asarray(sponge_pose[:3, 3], dtype=np.float64)
    paper_pos = np.asarray(paper_pose[:3, 3], dtype=np.float64)

    grasp_tgt = sponge_pos + np.array([0.0, jaw_y_offset_m, _GRASP_Z_OFFSET_M])
    pregrasp_tgt = grasp_tgt + np.array([0.0, 0.0, _PREGRASP_CLEARANCE_M])
    lift_tgt = grasp_tgt + np.array([0.0, 0.0, _LIFT_CLEARANCE_M])

    place_tgt = paper_pos + np.array([0.0, _PLACE_Y_OFFSET_M, _PLACE_Z_OFFSET_M])
    preplace_tgt = place_tgt + np.array([0.0, 0.0, _PREGRASP_CLEARANCE_M])

    seed_sponge = np.array(
        [-math.atan2(grasp_tgt[1], grasp_tgt[0]), 0.5, -0.5, 1.0, _WRIST_ROLL_ALIGN_RAD],
        dtype=np.float64,
    )
    seed_paper = np.array(
        [-math.atan2(place_tgt[1], place_tgt[0]), 0.5, -0.5, 1.0, _WRIST_ROLL_ALIGN_RAD],
        dtype=np.float64,
    )

    waypoints: list[tuple[str, np.ndarray, float]] = []
    q_cur = q_init_full.copy()

    def _solve_or_raise(label: str, pos: np.ndarray, seed: np.ndarray) -> np.ndarray:
        res = solve_approach_ik(pos, _tilted_radial_approach(pos), seed, arm_limits)
        if not res.success:
            raise RuntimeError(
                f"pick-and-place IK failed at {label}: "
                f"pos_err={res.position_error_m:.4f} m, dir_err={res.direction_error:.4f}"
            )
        return res.joint_angles

    q_pregrasp = _solve_or_raise("pregrasp", pregrasp_tgt, seed_sponge)
    q_grasp = _solve_or_raise("grasp", grasp_tgt, q_pregrasp)
    q_lift = _solve_or_raise("lift", lift_tgt, q_grasp)
    q_preplace = _solve_or_raise("preplace", preplace_tgt, seed_paper)
    q_place = _solve_or_raise("place", place_tgt, q_preplace)

    def _full(arm: np.ndarray, gripper: float) -> np.ndarray:
        return np.append(arm, gripper)

    waypoints.append(("open", _full(q_cur[:5], GRIPPER_OPEN_RAD), 0.8))
    waypoints.append(("pregrasp", _full(q_pregrasp, GRIPPER_OPEN_RAD), 0.8))
    waypoints.append(("grasp", _full(q_grasp, GRIPPER_OPEN_RAD), 0.6))
    waypoints.append(("close", _full(q_grasp, GRIPPER_CLOSED_RAD), 0.8))
    waypoints.append(("lift", _full(q_lift, GRIPPER_CLOSED_RAD), 0.6))
    waypoints.append(("preplace", _full(q_preplace, GRIPPER_CLOSED_RAD), 1.0))
    waypoints.append(("place", _full(q_place, GRIPPER_CLOSED_RAD), 0.6))
    waypoints.append(("release", _full(q_place, GRIPPER_OPEN_RAD), 0.8))
    waypoints.append(("retreat", _full(q_preplace, GRIPPER_OPEN_RAD), 0.5))

    rows: list[np.ndarray] = [q_init_full[None, :]]
    phases: list[str] = ["start"]
    for name, q_target, duration_s in waypoints:
        seg = _cubic_segment(q_cur, q_target, duration_s, dt_s)
        rows.append(seg)
        phases.extend([name] * seg.shape[0])
        q_cur = q_target

    q_mat = np.vstack(rows)
    timestamps = np.arange(q_mat.shape[0], dtype=np.float64) * dt_s
    positions = {name: q_mat[:, idx] for idx, name in enumerate(JOINT_NAMES)}
    return JointTrajectory(timestamps_s=timestamps, positions_rad=positions, phases=tuple(phases))
