"""Shared types and helpers for the push-then-grasp skills.

A *skill* is a small, composable behaviour with a :attr:`SkillResult`: a name, a
success flag, a human-readable reason, and the :class:`JointTrajectory` it drove.
Skills are built on the existing classical planning and control means
(:func:`so101_classical_control.planning.solve_approach_ik`,
:class:`so101_classical_control.planning.JointTrajectory`, and
:func:`so101_classical_control.control.execute_trajectory`).

These skills run on a :class:`~so101_classical_control.sim.SimBackend`; they read
the free body ``book`` through ``SimBackend.get_body_pose``, which has no
hardware meaning. Nothing here touches hardware or a network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from ..backend import JOINT_NAMES
from ..eval.preflight import SOFT_LIMIT_INSET_RAD, joint_limits_from_mjcf
from ..kinematics import ARM_JOINT_NAMES, forward_kinematics
from ..planning import JointTrajectory, solve_approach_ik
from ..sim.push_grasp_scene import push_grasp_scene_xml_path

__all__ = [
    "DEFAULT_DT_S",
    "SkillPlan",
    "SkillResult",
    "SkillSegment",
    "TrajectoryBuilder",
    "arm_joint_limits",
    "joint_vector",
    "radial_tilt_direction",
]

#: Timestep, seconds, used to digitise a skill's joint-space trajectory.
DEFAULT_DT_S: Final[float] = 0.02

#: Default tilt, radians, of the radial approach. A pure top-down or horizontal
#: gripper orientation is outside the 5-DoF arm's envelope near this workspace;
#: 45 degrees keeps both the push and the grasp inside the reachable set.
DEFAULT_TILT_RAD: Final[float] = math.radians(45.0)


def arm_joint_limits() -> list[tuple[float, float]]:
    """Return the five arm-joint ``jnt_range`` values of the push-then-grasp MJCF."""
    limits = joint_limits_from_mjcf(push_grasp_scene_xml_path())
    return [limits[name] for name in ARM_JOINT_NAMES]


def joint_vector(positions: dict[str, float]) -> np.ndarray:
    """Return the six joint values in ``JOINT_NAMES`` order as a float array."""
    return np.array([float(positions[name]) for name in JOINT_NAMES], dtype=np.float64)


def radial_tilt_direction(position: np.ndarray, tilt_rad: float) -> np.ndarray:
    """Return a unit approach direction tilted ``tilt_rad`` from world ``-Z`` outward.

    The direction points away from the base in the ``x, y`` plane of
    ``position``; ``tilt_rad = 0`` is straight down. This matches the tilted
    radial approach the pick-and-place planner uses for the same 5-DoF arm.
    """
    radius_yaw = math.atan2(float(position[1]), float(position[0]))
    return np.array(
        [
            math.sin(tilt_rad) * math.cos(radius_yaw),
            math.sin(tilt_rad) * math.sin(radius_yaw),
            -math.cos(tilt_rad),
        ],
        dtype=np.float64,
    )


def pinch_position(arm_angles: np.ndarray) -> np.ndarray:
    """Return the gripper jaw-midpoint position for five arm angles (base frame)."""
    transform = forward_kinematics(arm_angles)
    from ..goals import GRASP_PINCH_OFFSET

    return transform[:3, 3] + transform[:3, :3] @ GRASP_PINCH_OFFSET


@dataclass(frozen=True)
class SkillResult:
    """Outcome of one skill.

    Attributes
    ----------
    skill
        The skill name (``"approach"``, ``"push"``, or ``"grasp"``).
    success
        Whether the skill's own success criterion was met, measured from sim state.
    reason
        Short English explanation; on failure it states what failed.
    trajectory
        The executed joint trajectory, or ``None`` if planning failed.
    commanded_rad, measured_rad
        Recorded joint commands and readings, one list per joint, or ``None``.
    timestamps_s
        Recorded times, one per step.
    detail
        Named measured quantities used by the success criterion.
    """

    skill: str
    success: bool
    reason: str
    trajectory: JointTrajectory | None = None
    commanded_rad: dict[str, list[float]] | None = None
    measured_rad: dict[str, list[float]] | None = None
    timestamps_s: tuple[float, ...] = ()
    detail: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SkillSegment:
    """One joint-space segment of a planned skill: its endpoint, duration, phase."""

    q_end: tuple[float, ...]
    duration_s: float
    phase: str


@dataclass(frozen=True)
class SkillPlan:
    """Pure planning output for a skill: no commands, no motion.

    :meth:`Skill.plan` solves the skill's IK from the current backend state and
    returns this value without commanding joints or stepping the simulation. The
    endpoints in :attr:`segments` are the commanded rest-to-rest segment targets,
    so they are the joint targets a preview reports to the safety gate.

    ``ok`` is ``False`` when planning failed (for example an unreachable IK); the
    caller then records a failed outcome and never executes the skill.
    """

    name: str
    ok: bool
    reason: str
    segments: tuple[SkillSegment, ...] = ()
    detail: dict[str, float] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    def build_trajectory(
        self, q_start: np.ndarray, dt_s: float = DEFAULT_DT_S
    ) -> JointTrajectory:
        """Digitise the planned segments into a :class:`JointTrajectory` from ``q_start``."""
        builder = TrajectoryBuilder(q_start, dt_s)
        for segment in self.segments:
            q_end = np.asarray(segment.q_end, dtype=np.float64)
            builder.add_segment(q_end, segment.duration_s, segment.phase)
        return builder.build()

    def waypoints(self) -> tuple[dict[str, float], ...]:
        """Return the segment endpoints as joint-name to radians mappings."""
        return tuple(
            {name: float(value) for name, value in zip(JOINT_NAMES, segment.q_end, strict=True)}
            for segment in self.segments
        )


class TrajectoryBuilder:
    """Accumulate rest-to-rest cubic joint segments into one :class:`JointTrajectory`."""

    def __init__(self, q_start: np.ndarray, dt_s: float = DEFAULT_DT_S) -> None:
        self.dt_s = float(dt_s)
        self._rows: list[np.ndarray] = [np.asarray(q_start, dtype=np.float64).reshape(1, -1)]
        self._phases: list[str] = ["start"]

    def add_segment(self, q_end: np.ndarray, duration_s: float, phase: str) -> None:
        """Append a cubic blend from the last row to ``q_end`` over ``duration_s``."""
        q_end = np.asarray(q_end, dtype=np.float64)
        steps = max(2, int(round(float(duration_s) / self.dt_s)))
        blend = np.linspace(0.0, 1.0, steps + 1)[1:]
        smooth = (3.0 * blend**2 - 2.0 * blend**3)[:, None]
        start = self._rows[-1][-1]
        segment = start[None, :] + smooth * (q_end - start)[None, :]
        self._rows.append(segment)
        self._phases.extend([phase] * segment.shape[0])

    def build(self) -> JointTrajectory:
        """Return the accumulated trajectory."""
        matrix = np.vstack(self._rows)
        timestamps = np.arange(matrix.shape[0], dtype=np.float64) * self.dt_s
        positions = {
            name: matrix[:, index] for index, name in enumerate(JOINT_NAMES)
        }
        return JointTrajectory(
            timestamps_s=timestamps, positions_rad=positions, phases=tuple(self._phases)
        )


def solve_with_inset(
    target_pinch_m: np.ndarray,
    finger_dir: np.ndarray,
    seed_arm: np.ndarray,
    arm_limits: list[tuple[float, float]],
):
    """Solve 5-DoF approach IK with the standard soft-limit inset, never clipping outside it."""
    return solve_approach_ik(
        target_pinch_m,
        finger_dir,
        seed_arm,
        arm_limits,
        inset_rad=SOFT_LIMIT_INSET_RAD,
    )
