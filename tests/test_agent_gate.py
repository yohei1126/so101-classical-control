"""Tests for the safety gate and the workspace bounds (Issue #54)."""

from __future__ import annotations

import math

import pytest

from so101_classical_control.agent.executor import (
    JOINT_LIMIT_VIOLATION_WAYPOINT,
    WORKSPACE_VIOLATION_WAYPOINT,
    FakeSkillExecutor,
)
from so101_classical_control.agent.gate import gate_for_scene
from so101_classical_control.agent.interfaces import (
    SKILL_NAMES,
    Plan,
    SkillStep,
)
from so101_classical_control.agent.planner import plan_from_params
from so101_classical_control.agent.workspace import DEFAULT_WORKSPACE, WorkspaceBounds
from so101_classical_control.eval.preflight import SOFT_LIMIT_INSET_RAD
from so101_classical_control.kinematics import ARM_JOINT_NAMES, forward_kinematics


def _full_plan() -> Plan:
    return plan_from_params(
        [
            {"skill": "approach", "params": {}},
            {"skill": "push", "params": {"distance_m": 0.05}},
            {"skill": "grasp", "params": {}},
            {"skill": "place", "params": {}},
        ]
    )


def test_default_gate_accepts_in_limit_plan() -> None:
    gate = gate_for_scene()
    executor = FakeSkillExecutor()
    decision = gate.check(_full_plan(), executor)
    assert decision.allowed is True
    assert decision.violations == ()
    assert decision.checked_steps == 4
    assert decision.checked_waypoints > 0


def test_gate_rejects_joint_limit_without_executing() -> None:
    gate = gate_for_scene()
    executor = FakeSkillExecutor(previews={"approach": (JOINT_LIMIT_VIOLATION_WAYPOINT,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("shoulder_pan" in v for v in decision.violations)
    # The gate only previewed; nothing was executed.
    assert executor.executed == []


def test_gate_rejects_workspace_floor() -> None:
    gate = gate_for_scene()
    executor = FakeSkillExecutor(previews={"approach": (WORKSPACE_VIOLATION_WAYPOINT,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("below the desk floor" in v for v in decision.violations)


def test_gate_rejects_empty_plan() -> None:
    gate = gate_for_scene()
    decision = gate.check(Plan(()), FakeSkillExecutor())
    assert decision.allowed is False
    assert "empty" in decision.reason


def test_gate_rejects_unimplemented_skill() -> None:
    gate = gate_for_scene()
    executor = FakeSkillExecutor(skill_names=("approach", "grasp"))
    decision = gate.check(Plan((SkillStep("push"),)), executor)
    assert decision.allowed is False
    assert "not implemented" in decision.violations[0]


def test_gate_rejects_missing_waypoints() -> None:
    gate = gate_for_scene()
    executor = FakeSkillExecutor(previews={"approach": ()})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert "previewed no waypoints" in decision.violations[0]


class _ExplodingExecutor(FakeSkillExecutor):
    def joint_targets_preview(self, skill, params):  # noqa: ANN001
        raise RuntimeError("preview broke")


def test_gate_records_preview_exception_as_violation() -> None:
    gate = gate_for_scene()
    decision = gate.check(Plan((SkillStep("approach"),)), _ExplodingExecutor())
    assert decision.allowed is False
    assert "preview failed" in decision.violations[0]


def test_gate_rejects_missing_arm_joint() -> None:
    gate = gate_for_scene()
    partial = {name: 0.0 for name in ARM_JOINT_NAMES[:3]}
    executor = FakeSkillExecutor(previews={"approach": (partial,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("missing arm joint" in v for v in decision.violations)


def test_gate_rejects_missing_gripper() -> None:
    # The gripper is a commanded joint, so a waypoint that omits it is rejected
    # exactly like one missing an arm joint, with no command issued.
    gate = gate_for_scene()
    waypoint = {name: 0.0 for name in ARM_JOINT_NAMES}
    executor = FakeSkillExecutor(previews={"approach": (waypoint,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("missing joint 'gripper'" in v for v in decision.violations)
    assert executor.executed == []


def test_gate_rejects_non_numeric_and_non_finite() -> None:
    gate = gate_for_scene()
    bad_type = {**{name: 0.0 for name in ARM_JOINT_NAMES}, "shoulder_pan": "zero"}
    executor = FakeSkillExecutor(previews={"approach": (bad_type,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("not a number" in v for v in decision.violations)

    inf_waypoint = {**{name: 0.0 for name in ARM_JOINT_NAMES}, "shoulder_lift": math.inf}
    executor = FakeSkillExecutor(previews={"approach": (inf_waypoint,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("not finite" in v for v in decision.violations)


def test_gate_inset_is_rejected_at_exact_limit() -> None:
    # A target exactly on the joint limit is rejected because the gate keeps the
    # MuJoCo soft-limit inset inside it.
    from so101_classical_control.eval.preflight import joint_limits_from_mjcf
    from so101_classical_control.sim.scene import scene_xml_path

    limits = joint_limits_from_mjcf(scene_xml_path())
    gate = gate_for_scene()
    at_limit = {name: 0.0 for name in ARM_JOINT_NAMES}
    at_limit["shoulder_pan"] = limits["shoulder_pan"][1]
    executor = FakeSkillExecutor(previews={"approach": (at_limit,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert SOFT_LIMIT_INSET_RAD > 0


def test_gate_rejects_gripper_out_of_range() -> None:
    # The gripper is a commanded joint with its own hinge range; a target far
    # outside it must be rejected even though it does not move the tool pose.
    gate = gate_for_scene()
    waypoint = {name: 0.0 for name in ARM_JOINT_NAMES}
    waypoint["gripper"] = 5.0
    executor = FakeSkillExecutor(previews={"approach": (waypoint,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("gripper" in v for v in decision.violations)


def test_gate_rejects_unknown_joint_name() -> None:
    # A misspelled joint must not slip a target past the checks.
    gate = gate_for_scene()
    waypoint = {name: 0.0 for name in ARM_JOINT_NAMES}
    waypoint["shoulder_pann"] = 0.0
    executor = FakeSkillExecutor(previews={"approach": (waypoint,)})
    decision = gate.check(Plan((SkillStep("approach"),)), executor)
    assert decision.allowed is False
    assert any("unknown joint" in v for v in decision.violations)


def test_workspace_bounds_default_facts() -> None:
    assert DEFAULT_WORKSPACE.z_floor_m == 0.0
    assert DEFAULT_WORKSPACE.violation(0.0, 0.0, 0.1) is None
    assert DEFAULT_WORKSPACE.violation(0.0, 0.0, -0.01) is not None


def test_workspace_does_not_check_horizontal_reach() -> None:
    # The horizontal reach check was removed: the DH sum-of-link-lengths bound
    # already holds for every FK configuration, so a far-out horizontal point is
    # not a separate violation.
    assert DEFAULT_WORKSPACE.violation(10.0, 10.0, 0.1) is None


def test_workspace_bounds_custom() -> None:
    bounds = WorkspaceBounds(z_floor_m=0.02)
    assert bounds.violation(0.2, 0.0, 0.05) is None
    assert bounds.violation(0.2, 0.0, 0.01) is not None


def test_preview_waypoints_are_real_fk_positions() -> None:
    # Every default preview is inside limits and its FK tool point is inside the
    # documented box, which is exactly what the gate verifies.
    executor = FakeSkillExecutor()
    for skill in SKILL_NAMES:
        for waypoint in executor.joint_targets_preview(skill, {}):
            position = forward_kinematics([waypoint[name] for name in ARM_JOINT_NAMES])[:3, 3]
            assert DEFAULT_WORKSPACE.violation(*map(float, position)) is None


@pytest.mark.parametrize("skill", SKILL_NAMES)
def test_each_skill_preview_is_gate_clean(skill: str) -> None:
    gate = gate_for_scene()
    executor = FakeSkillExecutor()
    assert gate.check(Plan((SkillStep(skill),)), executor).allowed is True
