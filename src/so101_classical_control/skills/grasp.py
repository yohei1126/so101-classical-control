"""Grasp skill: pick the book from the overhanging board edge and lift it.

STAND-IN NOTICE
---------------
This is a classical, scripted grasp, kept under the skill name ``"grasp"`` so it
can later be replaced by the ACT policy used on the physical arm. It is a
simulation-only stand-in: it uses the vendored parallel-jaw gripper and real
MuJoCo contact to close on the 2 cm overhanging tongue, but nothing here has been
run on hardware, and it is not the ACT policy.

The book is grasped where its leading edge overhangs the board edge (see
:class:`~so101_classical_control.skills.push.PushSkill`), which is why the
sequence pushes first. With ``GraspParams(in_place=True)`` the same motion is
aimed at the book's centroid where it lies on the board; that attempt does not
lift the book (see ``docs/push_grasp.md``), which is the measured motivation for
pushing to the edge first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from ..control import execute_trajectory
from ..goals import GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD
from ..sim import SimBackend
from ..sim.push_grasp_scene import BOARD_EDGE_X_M, BOARD_TOP_Z_M, BOOK_HALF_EXTENTS_M
from .base import (
    DEFAULT_DT_S,
    DEFAULT_TILT_RAD,
    SkillPlan,
    SkillResult,
    SkillSegment,
    arm_joint_limits,
    joint_vector,
    radial_tilt_direction,
    solve_with_inset,
)

__all__ = ["GraspParams", "GraspSkill"]

#: Minimum rise of the book, metres, for the grasp to count as a lift.
GRASP_LIFT_MIN_M: Final[float] = 0.03
#: Time, seconds, the book must stay lifted after the lift for the grasp to count.
GRASP_HOLD_S: Final[float] = 0.3
#: Offset, metres, of the jaw midpoint along ``+Y`` to straddle the 6 cm book width.
#: Used only by the edge grasp; the in-place target is the book centroid.
GRASP_JAW_Y_OFFSET_M: Final[float] = 0.03
#: Wrist-roll seed, radians, that aligns the jaw opening across the book width.
GRASP_ROLL_RAD: Final[float] = -1.57
#: Smallest exposed tongue, metres, that the grasp aims at past the board edge.
_MIN_TONGUE_M: Final[float] = 0.003


@dataclass(frozen=True)
class GraspParams:
    """Parameters of the grasp skill."""

    jaw_y_offset_m: float = GRASP_JAW_Y_OFFSET_M
    roll_rad: float = GRASP_ROLL_RAD
    tilt_rad: float = DEFAULT_TILT_RAD
    #: Aim at the book's centroid where it lies instead of at the edge overhang.
    #: Used to measure that an in-place grasp on the starting layout does not lift
    #: the book; the default (``False``) is the edge grasp the sequence uses.
    in_place: bool = False
    pregrasp_height_m: float = 0.05
    lift_height_m: float = 0.06
    hold_s: float = GRASP_HOLD_S
    descent_duration_s: float = 1.0
    close_duration_s: float = 1.0
    lift_duration_s: float = 1.0


class GraspSkill:
    """Classical stand-in grasp of the overhanging book at the board edge.

    This stands in for the ACT policy and is purposely named ``"grasp"`` so ACT
    can later replace it. It uses real MuJoCo contact on the vendored gripper but
    has not been run on hardware.
    """

    name = "grasp"

    def plan(self, backend: SimBackend, params: GraspParams | None = None) -> SkillPlan:
        """Plan the grasp from the current state without moving the arm."""
        params = params or GraspParams()
        limits = arm_joint_limits()
        book_before = backend.get_body_pose("book")
        center = book_before[:3, 3]
        half_x = BOOK_HALF_EXTENTS_M[0]

        leading_edge = float(center[0]) + half_x
        overhang = leading_edge - BOARD_EDGE_X_M
        if params.in_place:
            # Aim at the book's centroid where it lies on the board, instead of at
            # the edge overhang. This target does not apply ``jaw_y_offset_m``;
            # that offset belongs to the edge grasp in the ``else`` branch.
            grasp_x = float(center[0])
            grasp_y = float(center[1])
        else:
            grasp_x = BOARD_EDGE_X_M + max(_MIN_TONGUE_M, overhang / 2.0)
            grasp_y = float(center[1]) + params.jaw_y_offset_m
        grasp_target = np.array([grasp_x, grasp_y, float(center[2])])
        pre_target = grasp_target + np.array([0.0, 0.0, params.pregrasp_height_m])
        lift_target = grasp_target + np.array([0.0, 0.0, params.lift_height_m])

        q0 = joint_vector(backend.read_joint_positions())
        seed = np.array(
            [q0[0], q0[1], q0[2], q0[3], params.roll_rad], dtype=np.float64
        )
        grasp_solution = solve_with_inset(
            grasp_target, radial_tilt_direction(grasp_target, params.tilt_rad), seed, limits
        )
        if not grasp_solution.success:
            return self._failed(
                "grasp IK unreachable at the edge",
                grasp_solution.position_error_m,
                grasp_solution.direction_error,
            )
        pre_solution = solve_with_inset(
            pre_target, radial_tilt_direction(pre_target, params.tilt_rad), seed, limits
        )
        if not pre_solution.success:
            return self._failed(
                "grasp IK unreachable at the pre-grasp hover",
                pre_solution.position_error_m,
                pre_solution.direction_error,
            )
        lift_solution = solve_with_inset(
            lift_target,
            radial_tilt_direction(lift_target, params.tilt_rad),
            grasp_solution.joint_angles,
            limits,
        )
        if not lift_solution.success:
            return self._failed(
                "grasp IK unreachable at the lift pose",
                lift_solution.position_error_m,
                lift_solution.direction_error,
            )

        segments = (
            self._segment(
                pre_solution.joint_angles, GRIPPER_OPEN_RAD, params.descent_duration_s, "pregrasp"
            ),
            self._segment(
                grasp_solution.joint_angles, GRIPPER_OPEN_RAD, params.descent_duration_s, "grasp"
            ),
            self._segment(
                grasp_solution.joint_angles, GRIPPER_CLOSED_RAD, params.close_duration_s, "close"
            ),
            self._segment(
                lift_solution.joint_angles, GRIPPER_CLOSED_RAD, params.lift_duration_s, "lift"
            ),
        )
        return SkillPlan(
            self.name,
            True,
            "grasp planned",
            segments=segments,
            data={"q0": q0, "center": center, "overhang": overhang, "hold_s": params.hold_s},
        )

    def run(
        self,
        backend: SimBackend,
        params: GraspParams | None = None,
        *,
        dt_s: float = DEFAULT_DT_S,
        on_step: Callable[[int], None] | None = None,
    ) -> SkillResult:
        params = params or GraspParams()
        plan = self.plan(backend, params)
        if not plan.ok:
            return SkillResult(self.name, False, plan.reason, trajectory=None, detail=plan.detail)

        trajectory = plan.build_trajectory(plan.data["q0"], dt_s)
        commanded, measured, timestamps = execute_trajectory(
            backend, trajectory, on_step=on_step
        )
        backend.step(params.hold_s)

        center = plan.data["center"]
        half_z = BOOK_HALF_EXTENTS_M[2]
        book_after = backend.get_body_pose("book")
        lifted = float(book_after[2, 3]) - float(center[2])
        success = lifted >= GRASP_LIFT_MIN_M and float(book_after[2, 3]) > (
            BOARD_TOP_Z_M + half_z
        )
        reason = (
            f"book lifted {lifted:.4f} m and held {params.hold_s:.2f} s"
            if success
            else f"book not lifted: rise={lifted:.4f} m < {GRASP_LIFT_MIN_M} m"
        )
        return SkillResult(
            self.name,
            success,
            reason,
            trajectory=trajectory,
            commanded_rad=commanded,
            measured_rad=measured,
            timestamps_s=tuple(timestamps),
            detail={"lift_m": lifted, "overhang_before_grasp_m": plan.data["overhang"]},
        )

    def _segment(
        self, arm_angles: np.ndarray, gripper: float, duration_s: float, phase: str
    ) -> SkillSegment:
        """Return a segment endpoint from five arm angles plus a gripper value."""
        values = (*arm_angles, gripper)
        return SkillSegment(tuple(float(value) for value in values), duration_s, phase)

    def _failed(self, reason: str, position_error_m: float, direction_error: float) -> SkillPlan:
        return SkillPlan(
            self.name,
            False,
            reason,
            detail={
                "position_error_m": float(position_error_m),
                "direction_error": float(direction_error),
            },
        )
