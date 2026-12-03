"""Push skill: move the flat book along a straight line to the board edge.

The gripper is closed into a single blade, lowered behind the book, and moved
along ``+X`` in the desk plane so its jaw/knuckles contact the book and slide it
to the board edge, stopping with a small overhang and the book still supported.
All waypoints are IK solutions with the standard soft-limit inset; any
unreachable waypoint makes the skill fail instead of being silently clipped.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from ..control import execute_trajectory
from ..goals import GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD
from ..sim import SimBackend
from ..sim.push_grasp_scene import (
    BOARD_EDGE_X_M,
    BOARD_HALF_EXTENTS_M,
    BOARD_TOP_Z_M,
    BOOK_HALF_EXTENTS_M,
)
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

__all__ = ["PushParams", "PushSkill"]

#: Minimum ``+X`` displacement, metres, for the push to count as having moved the book.
PUSH_MIN_TRAVEL_M: Final[float] = 0.06
#: Smallest allowed overhang, metres, of the book past the board edge (still on the desk).
MIN_EDGE_OVERHANG_M: Final[float] = 0.0
#: Largest allowed overhang, metres, past the board edge (beyond this it is falling).
MAX_EDGE_OVERHANG_M: Final[float] = 0.03
#: Tolerance, metres, on the book resting height above the board top.
BOOK_Z_TOL_M: Final[float] = 0.01


@dataclass(frozen=True)
class PushParams:
    """Parameters of the push skill."""

    overhang_m: float = 0.02
    tilt_rad: float = DEFAULT_TILT_RAD
    pre_height_m: float = 0.04
    retract_height_m: float = 0.08
    n_waypoints: int = 8
    descent_duration_s: float = 1.0
    push_step_duration_s: float = 0.5
    retract_duration_s: float = 1.0


class PushSkill:
    """Push the book to the board edge with the closed gripper, along ``+X``."""

    name = "push"

    def plan(self, backend: SimBackend, params: PushParams | None = None) -> SkillPlan:
        """Plan the push from the current state without moving the arm."""
        params = params or PushParams()
        limits = arm_joint_limits()
        book_before = backend.get_body_pose("book")
        center = book_before[:3, 3]
        half_x = BOOK_HALF_EXTENTS_M[0]

        contact_x = float(center[0]) - half_x
        target_center_x = BOARD_EDGE_X_M - half_x + float(params.overhang_m)
        end_x = target_center_x - half_x
        plane_z = float(center[2])
        plane_y = float(center[1])

        q0 = joint_vector(backend.read_joint_positions())
        arm_seed = q0[:5]

        # Solve from the far end first, then walk back to the contact pose, seeding
        # each solve with the previous one so the arm stays on one IK branch.
        end_target = np.array([end_x, plane_y, plane_z])
        end_solution = solve_with_inset(
            end_target, radial_tilt_direction(end_target, params.tilt_rad), arm_seed, limits
        )
        if not end_solution.success:
            return self._failed(
                "push IK unreachable at the far end",
                end_solution.position_error_m,
                end_solution.direction_error,
            )

        xs = np.linspace(end_x, contact_x, max(2, params.n_waypoints))
        solutions = {round(float(xs[0]), 6): end_solution}
        seed = end_solution.joint_angles
        for x in xs[1:]:
            target = np.array([float(x), plane_y, plane_z])
            solution = solve_with_inset(
                target, radial_tilt_direction(target, params.tilt_rad), seed, limits
            )
            if not solution.success:
                return self._failed(
                    f"push IK unreachable at x={float(x):.4f} m",
                    solution.position_error_m,
                    solution.direction_error,
                )
            solutions[round(float(x), 6)] = solution
            seed = solution.joint_angles

        contact_key = round(float(xs[-1]), 6)
        contact_solution = solutions[contact_key]
        pre_target = np.array([contact_x, plane_y, plane_z + params.pre_height_m])
        pre_solution = solve_with_inset(
            pre_target,
            radial_tilt_direction(pre_target, params.tilt_rad),
            contact_solution.joint_angles,
            limits,
        )
        if not pre_solution.success:
            return self._failed(
                "push IK unreachable at the pre-push hover",
                pre_solution.position_error_m,
                pre_solution.direction_error,
            )
        retract_target = np.array([contact_x, plane_y, plane_z + params.retract_height_m])
        retract_solution = solve_with_inset(
            retract_target,
            radial_tilt_direction(retract_target, params.tilt_rad),
            end_solution.joint_angles,
            limits,
        )
        if not retract_solution.success:
            return self._failed(
                "push IK unreachable at the retract pose",
                retract_solution.position_error_m,
                retract_solution.direction_error,
            )

        segments: list[SkillSegment] = [
            self._segment(
                pre_solution.joint_angles,
                GRIPPER_OPEN_RAD,
                params.descent_duration_s,
                "prepush",
            ),
            self._segment(
                contact_solution.joint_angles,
                GRIPPER_CLOSED_RAD,
                params.descent_duration_s,
                "contact",
            ),
        ]
        for key in sorted(solutions):
            if key == contact_key:
                continue
            segments.append(
                self._segment(
                    solutions[key].joint_angles,
                    GRIPPER_CLOSED_RAD,
                    params.push_step_duration_s,
                    "push",
                )
            )
        segments.append(
            self._segment(
                retract_solution.joint_angles,
                GRIPPER_CLOSED_RAD,
                params.retract_duration_s,
                "retract",
            )
        )
        return SkillPlan(
            self.name,
            True,
            "push planned",
            segments=tuple(segments),
            data={"q0": q0, "center": center},
        )

    def run(
        self,
        backend: SimBackend,
        params: PushParams | None = None,
        *,
        dt_s: float = DEFAULT_DT_S,
        on_step: Callable[[int], None] | None = None,
    ) -> SkillResult:
        params = params or PushParams()
        plan = self.plan(backend, params)
        if not plan.ok:
            return SkillResult(self.name, False, plan.reason, trajectory=None, detail=plan.detail)

        trajectory = plan.build_trajectory(plan.data["q0"], dt_s)
        commanded, measured, timestamps = execute_trajectory(
            backend, trajectory, on_step=on_step
        )

        center = plan.data["center"]
        half_x, half_y, half_z = BOOK_HALF_EXTENTS_M
        book_after = backend.get_body_pose("book")
        after = book_after[:3, 3]
        travel = float(after[0]) - float(center[0])
        leading_edge = float(after[0]) + half_x
        edge_distance = leading_edge - BOARD_EDGE_X_M
        resting_error = abs(float(after[2]) - (BOARD_TOP_Z_M + half_z))
        # Support check: the book must stay over the board laterally and at its
        # resting height. (A trailing-edge x clause was removed: with the overhang
        # capped at MAX_EDGE_OVERHANG_M < 2 * half_x, the trailing edge is always
        # still over the board, so that clause could never fail and was vacuous.)
        still_on_board = (
            abs(float(after[1])) <= BOARD_HALF_EXTENTS_M[1] + half_y
            and resting_error <= BOOK_Z_TOL_M
        )
        success = (
            travel >= PUSH_MIN_TRAVEL_M
            and MIN_EDGE_OVERHANG_M <= edge_distance <= MAX_EDGE_OVERHANG_M
            and still_on_board
        )
        if success:
            reason = "book pushed to the board edge and still on the board"
        else:
            parts = []
            if travel < PUSH_MIN_TRAVEL_M:
                parts.append(f"travel {travel:.4f} m < {PUSH_MIN_TRAVEL_M} m")
            if not (MIN_EDGE_OVERHANG_M <= edge_distance <= MAX_EDGE_OVERHANG_M):
                parts.append(f"edge distance {edge_distance:.4f} m out of range")
            if not still_on_board:
                parts.append("book left the board")
            reason = "; ".join(parts)
        return SkillResult(
            self.name,
            success,
            reason,
            trajectory=trajectory,
            commanded_rad=commanded,
            measured_rad=measured,
            timestamps_s=tuple(timestamps),
            detail={
                "travel_m": travel,
                "final_edge_distance_m": edge_distance,
                "final_book_z_m": float(after[2]),
            },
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
