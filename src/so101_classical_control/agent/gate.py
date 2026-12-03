"""The safety gate: approve a plan before any command is issued (Issue #54).

For every step the gate calls :meth:`SkillExecutor.joint_targets_preview`, which
returns the joint-space waypoints the skill *would* command without moving
anything. It then checks each waypoint:

* every arm joint and ``gripper`` is present (a missing commanded joint is a
  rejection, so the intent of the waypoint is fully specified),
* every named joint (the five arm joints and ``gripper``) lies inside the MJCF
  ``jnt_range`` inset by
  :data:`~so101_classical_control.eval.preflight.SOFT_LIMIT_INSET_RAD`,
* no joint name outside :data:`so101_classical_control.backend.JOINT_NAMES` is
  present, so a misspelled joint cannot slip a target past the checks,
* the forward-kinematics tool position is at or above the documented desk floor
  (:class:`~.workspace.WorkspaceBounds`).

A rejected plan is never executed. The loop relies on this: :func:`run_agent`
executes nothing for a rejected plan, so no ``command_joint_targets`` is issued.

The gate previews the whole plan before any step executes, so a later step is
planned from the state at preview time (the initial state for a pre-execution
gate). Execution re-plans each skill after earlier skills move the arm and the
book, so a later step's commanded waypoints can differ from the ones checked
here. The gate is a joint-limit and workspace check on each previewed IK
endpoint, not a contact-physics simulation. See
:mod:`so101_classical_control.agent.sim_executor` for the measured statement of
that gap.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np

from ..backend import JOINT_NAMES
from ..eval.preflight import SOFT_LIMIT_INSET_RAD, joint_limits_from_mjcf
from ..kinematics import ARM_JOINT_NAMES, forward_kinematics
from ..sim.scene import scene_xml_path
from .interfaces import GateDecision, Plan, SkillExecutor
from .workspace import DEFAULT_WORKSPACE, WorkspaceBounds

#: Tolerance, radians, for the inclusive joint-limit comparison. The gate is
#: intentionally stricter than "inside the limit": a target must clear the inset.
_EPS: Final[float] = 1e-9


@dataclass(frozen=True)
class SafetyGate:
    """Check a plan against joint limits and the desk floor before execution.

    Attributes
    ----------
    joint_limits
        ``{joint_name: (low, high)}`` in radians, from the MJCF the executor
        drives. Construct with :func:`gate_for_scene` to read the shared scene.
    workspace
        Documented desk floor for the tool tip (the lowest allowed z).
    inset_rad
        Margin kept inside each joint limit; defaults to the MuJoCo preflight
        inset so a gate-approved target also passes the preflight target check.
    """

    joint_limits: Mapping[str, tuple[float, float]]
    workspace: WorkspaceBounds = DEFAULT_WORKSPACE
    inset_rad: float = SOFT_LIMIT_INSET_RAD

    def check(self, plan: Plan, executor: SkillExecutor) -> GateDecision:
        """Return the gate's decision on ``plan`` without issuing any command."""
        violations: list[str] = []
        waypoints_checked = 0

        if not plan.steps:
            return GateDecision(False, "empty plan", ("plan has no steps",), 0, 0)

        available = set(executor.skill_names)
        for index, step in enumerate(plan.steps):
            if step.skill not in available:
                violations.append(
                    f"step {index}: skill {step.skill!r} is not implemented by the executor "
                    f"({', '.join(sorted(available))})"
                )
                continue
            try:
                preview = executor.joint_targets_preview(step.skill, step.params)
            except Exception as error:  # a preview must never move the robot
                violations.append(f"step {index}: preview failed ({error})")
                continue
            if not preview:
                violations.append(f"step {index}: skill {step.skill!r} previewed no waypoints")
                continue
            for waypoint_index, waypoint in enumerate(preview):
                waypoints_checked += 1
                violations.extend(
                    f"step {index} waypoint {waypoint_index}: {problem}"
                    for problem in self._check_waypoint(waypoint)
                )

        if violations:
            reason = f"{len(violations)} violation(s) in plan"
            return GateDecision(
                False, reason, tuple(violations), len(plan.steps), waypoints_checked
            )
        return GateDecision(
            True, "plan inside joint limits and workspace", (), len(plan.steps), waypoints_checked
        )

    def _check_waypoint(self, waypoint: Mapping[str, float]) -> list[str]:
        """Return every joint-limit and workspace problem for one waypoint."""
        problems: list[str] = []
        values: dict[str, float] = {}
        for joint in ARM_JOINT_NAMES:
            if joint not in waypoint:
                problems.append(f"missing arm joint {joint!r}")
                continue
            value = waypoint[joint]
            if isinstance(value, bool) or not isinstance(value, int | float):
                problems.append(f"{joint}={value!r} is not a number")
                continue
            value = float(value)
            if not math.isfinite(value):
                problems.append(f"{joint}={value!r} is not finite")
                continue
            values[joint] = value
        if "gripper" not in waypoint:
            problems.append("missing joint 'gripper'")
        unknown = sorted(set(waypoint) - set(JOINT_NAMES))
        problems.extend(f"unknown joint {joint!r}" for joint in unknown)
        if problems:
            return problems

        for joint, value in values.items():
            limit = self.joint_limits.get(joint)
            if limit is None:
                problems.append(f"{joint}: no limit supplied to the gate")
                continue
            low, high = limit
            if not (low + self.inset_rad - _EPS <= value <= high - self.inset_rad + _EPS):
                problems.append(
                    f"{joint}={value:.6f} rad outside "
                    f"[{low + self.inset_rad:.6f}, {high - self.inset_rad:.6f}] rad"
                )

        # The gripper is not part of the arm chain (it does not move the tool
        # pose), but it is a commanded joint and must respect its range.
        gripper = waypoint["gripper"]
        if isinstance(gripper, bool) or not isinstance(gripper, int | float):
            problems.append(f"gripper={gripper!r} is not a number")
        elif not math.isfinite(float(gripper)):
            problems.append(f"gripper={gripper!r} is not finite")
        else:
            limit = self.joint_limits.get("gripper")
            if limit is None:
                problems.append("gripper: no limit supplied to the gate")
            else:
                low, high = limit
                value = float(gripper)
                if not (
                    low + self.inset_rad - _EPS <= value <= high - self.inset_rad + _EPS
                ):
                    problems.append(
                        f"gripper={value:.6f} rad outside "
                        f"[{low + self.inset_rad:.6f}, {high - self.inset_rad:.6f}] rad"
                    )
        if problems:
            return problems

        position = forward_kinematics(np.array([values[j] for j in ARM_JOINT_NAMES]))[:3, 3]
        violation = self.workspace.violation(
            float(position[0]), float(position[1]), float(position[2])
        )
        if violation is not None:
            problems.append(f"tool position {violation}")
        return problems


def gate_for_scene(
    xml_path: str | None = None,
    *,
    workspace: WorkspaceBounds = DEFAULT_WORKSPACE,
) -> SafetyGate:
    """Build a gate from the joint limits of the shared MuJoCo scene.

    ``xml_path`` defaults to the sponge-to-paper scene. This is the only place in
    the package that touches MuJoCo, and only to read ``jnt_range``.
    """
    limits = joint_limits_from_mjcf(xml_path or scene_xml_path())
    return SafetyGate(joint_limits=limits, workspace=workspace)
