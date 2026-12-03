"""Approach skill: move the open gripper to a hover pose above the book.

This is a plain point-to-point joint-space move. It exists so the composed
sequence has an explicit, auditable approach stage before the push.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from ..control import execute_trajectory
from ..goals import GRIPPER_OPEN_RAD
from ..kinematics import ARM_JOINT_NAMES
from ..sim import SimBackend
from ..sim.push_grasp_scene import BOOK_HALF_EXTENTS_M
from .base import (
    DEFAULT_DT_S,
    DEFAULT_TILT_RAD,
    SkillPlan,
    SkillResult,
    SkillSegment,
    arm_joint_limits,
    joint_vector,
    pinch_position,
    radial_tilt_direction,
    solve_with_inset,
)

__all__ = ["ApproachParams", "ApproachSkill"]

#: Distance, metres, within which the measured pinch must reach the hover target.
APPROACH_TOL_M: Final[float] = 0.01


@dataclass(frozen=True)
class ApproachParams:
    """Parameters of the approach skill.

    ``target_pinch_m`` overrides the default hover-above-book target; the tests
    use it to ask for an unreachable point and check that failure is reported.
    """

    hover_height_m: float = 0.06
    tilt_rad: float = DEFAULT_TILT_RAD
    duration_s: float = 1.0
    target_pinch_m: tuple[float, float, float] | None = None


class ApproachSkill:
    """Move the open gripper to a hover pose above the book's push-contact point."""

    name = "approach"

    def plan(
        self, backend: SimBackend, params: ApproachParams | None = None
    ) -> SkillPlan:
        """Plan the approach from the current state without moving the arm."""
        params = params or ApproachParams()
        limits = arm_joint_limits()
        book = backend.get_body_pose("book")
        book_center = book[:3, 3]

        if params.target_pinch_m is not None:
            target = np.asarray(params.target_pinch_m, dtype=np.float64)
        else:
            contact = np.array(
                [
                    float(book_center[0]) - BOOK_HALF_EXTENTS_M[0],
                    float(book_center[1]),
                    float(book_center[2]),
                ]
            )
            target = contact + np.array([0.0, 0.0, float(params.hover_height_m)])

        q0 = joint_vector(backend.read_joint_positions())
        direction = radial_tilt_direction(target, params.tilt_rad)
        solution = solve_with_inset(target, direction, q0[: len(ARM_JOINT_NAMES)], limits)
        if not solution.success:
            return SkillPlan(
                self.name,
                False,
                f"approach IK unreachable: pos_err={solution.position_error_m:.4f} m, "
                f"dir_err={solution.direction_error:.4f}",
                detail={
                    "position_error_m": float(solution.position_error_m),
                    "direction_error": float(solution.direction_error),
                },
            )

        q_end = np.append(solution.joint_angles, GRIPPER_OPEN_RAD)
        return SkillPlan(
            self.name,
            True,
            "approach planned",
            segments=(
                SkillSegment(tuple(float(value) for value in q_end), params.duration_s, "approach"),
            ),
            data={"q0": q0, "target": target, "tilt_rad": params.tilt_rad},
        )

    def run(
        self,
        backend: SimBackend,
        params: ApproachParams | None = None,
        *,
        dt_s: float = DEFAULT_DT_S,
        on_step: Callable[[int], None] | None = None,
    ) -> SkillResult:
        params = params or ApproachParams()
        plan = self.plan(backend, params)
        if not plan.ok:
            return SkillResult(self.name, False, plan.reason, trajectory=None, detail=plan.detail)

        trajectory = plan.build_trajectory(plan.data["q0"], dt_s)
        commanded, measured, timestamps = execute_trajectory(
            backend, trajectory, on_step=on_step
        )

        target = plan.data["target"]
        measured_arm = np.array([measured[name][-1] for name in ARM_JOINT_NAMES])
        reached = pinch_position(measured_arm)
        residual = float(np.linalg.norm(target - reached))
        success = residual <= APPROACH_TOL_M
        reason = (
            "reached hover pose"
            if success
            else f"hover pose not reached: residual={residual:.4f} m"
        )
        return SkillResult(
            self.name,
            success,
            reason,
            trajectory=trajectory,
            commanded_rad=commanded,
            measured_rad=measured,
            timestamps_s=tuple(timestamps),
            detail={"residual_m": residual, "tilt_rad": math.degrees(plan.data["tilt_rad"])},
        )
