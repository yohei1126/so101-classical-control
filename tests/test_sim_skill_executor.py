"""Tests for the SimBackend :class:`SkillExecutor` adapter and its demo.

All tests are headless, deterministic, and offline. They drive the real
push-then-grasp simulation through one :func:`run_agent` call and check the
adapter's invariants: the preview never moves the arm, execution maps measured
skill failures honestly, unknown parameters and the absent ``place`` skill fail
closed, and the failure-then-retry demo succeeds from the state the failed first
attempt left behind. No network is opened; a socket tripwire proves it.
"""

from __future__ import annotations

import json
import socket
import urllib.request

import numpy as np
import pytest

from so101_classical_control.agent import SIM_SKILL_NAMES, SimSkillExecutor, sim_demo
from so101_classical_control.agent.gate import gate_for_scene
from so101_classical_control.agent.interfaces import SkillExecutionError, SkillOutcome
from so101_classical_control.agent.llm import StubLLM
from so101_classical_control.agent.loop import run_agent
from so101_classical_control.agent.planner import SkillPlanner
from so101_classical_control.backend import JOINT_NAMES
from so101_classical_control.sim import SimBackend
from so101_classical_control.sim.push_grasp_scene import push_grasp_scene_xml_path
from so101_classical_control.skills import GraspParams, GraspSkill

_SCENE = push_grasp_scene_xml_path()

_INITIAL_PLAN = json.dumps({"steps": [{"skill": "grasp", "params": {"in_place": True}}]})
_RETRY_PLAN = json.dumps(
    {
        "steps": [
            {"skill": "approach", "params": {}},
            {"skill": "push", "params": {}},
            {"skill": "grasp", "params": {}},
        ]
    }
)
_INSTRUCTION = sim_demo.INSTRUCTION


@pytest.fixture
def backend():
    """A fresh push-then-grasp simulation backend for one test."""
    with SimBackend(_SCENE) as sim:
        yield sim


def _checksum(backend: SimBackend):
    """Return a comparable snapshot of book pose, joints, and time."""
    pose = backend.get_body_pose("book").copy()
    joints = tuple(sorted(backend.read_joint_positions().items()))
    return pose, joints, backend.time_s


def _assert_unchanged(before, after) -> None:
    """Assert the book pose, joints, and time of two snapshots match exactly."""
    np.testing.assert_array_equal(before[0], after[0])
    assert before[1] == after[1]
    assert before[2] == after[2]


def _run_failure_then_retry(backend: SimBackend):
    """Run the failure-then-retry storyline once and return (record, executor, judge)."""
    initial_z = float(backend.get_body_pose("book")[2, 3])
    executor = SimSkillExecutor(backend)
    judge = sim_demo.MeasuredGraspJudge(backend, initial_z)
    llm = StubLLM([_INITIAL_PLAN, _RETRY_PLAN])
    record = run_agent(
        _INSTRUCTION,
        executor,
        SkillPlanner(llm),
        judge,
        gate_for_scene(_SCENE),
    )
    return record, executor, judge


def _run_single_plan(backend: SimBackend, plan: dict):
    """Run one scripted plan through :func:`run_agent`; return (record, executor)."""
    executor = SimSkillExecutor(backend)
    llm = StubLLM([json.dumps(plan)])
    judge = sim_demo.MeasuredGraspJudge(backend, float(backend.get_body_pose("book")[2, 3]))
    record = run_agent(
        _INSTRUCTION,
        executor,
        SkillPlanner(llm),
        judge,
        gate_for_scene(_SCENE),
    )
    return record, executor


def test_skill_names_are_the_three_implemented_skills(backend) -> None:
    executor = SimSkillExecutor(backend)
    assert executor.skill_names == ("approach", "push", "grasp")
    assert executor.skill_names == SIM_SKILL_NAMES
    assert "place" not in executor.skill_names


@pytest.mark.parametrize(
    ("skill", "params"),
    [
        ("approach", {}),
        ("push", {}),
        ("grasp", {}),
        ("grasp", {"in_place": True}),
    ],
)
def test_preview_does_not_move_the_sim(backend, skill, params) -> None:
    executor = SimSkillExecutor(backend)
    before = _checksum(backend)

    waypoints = executor.joint_targets_preview(skill, params)

    after = _checksum(backend)
    assert waypoints
    for waypoint in waypoints:
        assert set(waypoint) == set(JOINT_NAMES)
        assert all(np.isfinite(value) for value in waypoint.values())
    np.testing.assert_array_equal(before[0], after[0])  # book pose unchanged
    assert before[1] == after[1]  # joint positions unchanged
    assert before[2] == after[2]  # time unchanged
    assert executor.executed_skills == []  # preview issued no command


def test_preview_returns_segment_endpoints(backend) -> None:
    executor = SimSkillExecutor(backend)
    assert len(executor.joint_targets_preview("approach", {})) == 1
    assert len(executor.joint_targets_preview("grasp", {})) == 4


def test_preview_never_commands_joints(backend, monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*args, **kwargs):  # noqa: ANN001, ANN002
        raise AssertionError("preview must not command joints")

    monkeypatch.setattr(backend, "command_joint_targets", _forbidden)
    executor = SimSkillExecutor(backend)
    for skill, params in [("approach", {}), ("push", {}), ("grasp", {})]:
        executor.joint_targets_preview(skill, params)


def test_execute_maps_measured_success(backend) -> None:
    executor = SimSkillExecutor(backend)
    assert executor.execute("approach", {}).success is True
    assert executor.execute("push", {}).success is True
    grasp = executor.execute("grasp", {})
    assert grasp.success is True
    assert grasp.skill == "grasp"
    assert grasp.stage == "grasp"


def test_execute_maps_failure_and_never_fakes_success(backend) -> None:
    executor = SimSkillExecutor(backend)
    outcome = executor.execute("grasp", {"in_place": True})
    assert outcome.success is False
    assert "not lifted" in outcome.detail


def test_execute_unreachable_ik_is_a_failed_outcome(backend) -> None:
    executor = SimSkillExecutor(backend)
    before = _checksum(backend)
    outcome = executor.execute("approach", {"hover_height_m": 5.0})
    assert outcome.success is False
    assert "unreachable" in outcome.detail.lower()
    # A failed plan must not have moved the arm.
    after = _checksum(backend)
    assert before[1] == after[1]
    assert before[2] == after[2]


def test_place_is_not_implemented(backend) -> None:
    executor = SimSkillExecutor(backend)
    with pytest.raises(SkillExecutionError):
        executor.joint_targets_preview("place", {})
    with pytest.raises(SkillExecutionError):
        executor.execute("place", {})


def test_unknown_and_tuple_params_fail_closed(backend) -> None:
    executor = SimSkillExecutor(backend)
    for bad in ({"bogus": 1}, {"target_pinch_m": 0.1}, {"in_place": "yes"}):
        with pytest.raises(SkillExecutionError):
            executor.execute("grasp", bad)
    with pytest.raises(SkillExecutionError):
        executor.joint_targets_preview("approach", {"n_waypoints": 4})  # wrong skill


def test_empty_params_use_defaults(backend) -> None:
    executor = SimSkillExecutor(backend)
    assert len(executor.joint_targets_preview("approach", {})) == 1


def test_capture_images_returns_both_cameras(backend) -> None:
    executor = SimSkillExecutor(backend)
    images = executor.capture_images()
    assert set(images) == {"top_cam", "wrist_cam"}
    for image in images.values():
        assert image.dtype == np.uint8
        assert image.ndim == 3 and image.shape[2] == 3


def test_grasp_is_documented_as_a_standin() -> None:
    from so101_classical_control.agent import sim_executor

    doc = (sim_executor.__doc__ or "").lower()
    assert "stand-in" in doc
    assert "not a robot result" in doc


def test_failure_then_retry_in_one_run_agent_call(backend) -> None:
    record, executor, _ = _run_failure_then_retry(backend)

    assert record.retry_ran is True
    assert len(record.attempts) == 2  # exactly one retry, no third attempt
    assert record.attempts[0].judge["success"] is False
    assert record.attempts[0].outcomes[0]["success"] is False
    assert record.attempts[1].judge["success"] is True
    assert record.attempts[1].retry is True
    assert record.final_success is True
    assert "retry succeeded" in record.stopped_reason

    # Commands were issued only for a gate-approved plan.
    for attempt in record.attempts:
        if attempt.commands_issued:
            assert attempt.gate is not None and attempt.gate["allowed"] is True

    # Every execute call follows the previews for its attempt's plan.
    assert [(call["kind"], call["skill"]) for call in executor.calls] == [
        ("preview", "grasp"),
        ("execute", "grasp"),
        ("preview", "approach"),
        ("preview", "push"),
        ("preview", "grasp"),
        ("execute", "approach"),
        ("execute", "push"),
        ("execute", "grasp"),
    ]


def test_measured_lift_matches_the_verdict(backend) -> None:
    initial_z = float(backend.get_body_pose("book")[2, 3])
    record, executor, judge = _run_failure_then_retry(backend)
    final_rise = float(backend.get_body_pose("book")[2, 3]) - initial_z

    # Re-judge the recorded retry from the images and outcomes the loop produced,
    # and check the verdict agrees with the trial record and the measured rise.
    retry_outcomes = tuple(SkillOutcome(**outcome) for outcome in record.attempts[1].outcomes)
    verdict = judge.judge(_INSTRUCTION, executor.captures[1], retry_outcomes)
    assert verdict.to_dict() == record.attempts[1].judge
    assert verdict.success is True
    assert final_rise >= sim_demo.GRASP_LIFT_MIN_M
    assert final_rise == pytest.approx(
        float(record.attempts[1].judge["reason"].split("book rise ")[1].split(" m")[0]),
        abs=1e-4,
    )

    # The first attempt genuinely did not lift the book.
    assert record.attempts[0].judge["success"] is False


@pytest.mark.parametrize(
    ("skill", "params"),
    [
        ("grasp", {"hold_s": -1}),
        ("approach", {"duration_s": -1}),
        ("push", {"n_waypoints": 0}),
        ("push", {"n_waypoints": 1}),
    ],
)
def test_invalid_ranges_fail_closed_and_do_not_crash(backend, skill, params) -> None:
    executor = SimSkillExecutor(backend)
    with pytest.raises(SkillExecutionError):
        executor.joint_targets_preview(skill, params)
    with pytest.raises(SkillExecutionError):
        executor.execute(skill, params)

    # Through run_agent the gate rejects the plan with zero commands and no raise.
    plan = {"steps": [{"skill": skill, "params": params}]}
    record, run_executor = _run_single_plan(backend, plan)
    assert record.attempts[0].gate["allowed"] is False
    assert record.attempts[0].commands_issued == 0
    assert run_executor.executed_skills == []


def test_zero_durations_stay_allowed(backend) -> None:
    executor = SimSkillExecutor(backend)
    # step(0) is a legal no-op, so zero stays an accepted value.
    assert len(executor.joint_targets_preview("approach", {"duration_s": 0.0})) == 1
    assert len(executor.joint_targets_preview("grasp", {"hold_s": 0.0})) == 4


def test_preview_gap_between_start_and_post_push_state(backend) -> None:
    executor = SimSkillExecutor(backend)
    before = _checksum(backend)

    start_preview = executor.joint_targets_preview("grasp", {})
    _assert_unchanged(before, _checksum(backend))

    assert executor.execute("approach", {}).success is True
    assert executor.execute("push", {}).success is True

    post_push_preview = executor.joint_targets_preview("grasp", {})
    # The measured gap on this scene: the post-push grasp is planned from the
    # moved book/arm, so at least one joint target differs from the start preview.
    assert post_push_preview != start_preview

    # The post-push preview matches the fresh plan a following execute would use.
    fresh = GraspSkill().plan(backend, GraspParams())
    assert fresh.ok is True
    assert fresh.waypoints() == post_push_preview


def test_gate_rejects_place_with_zero_commands_and_no_motion(backend) -> None:
    executor = SimSkillExecutor(backend)
    before = _checksum(backend)
    llm = StubLLM([json.dumps({"steps": [{"skill": "place", "params": {}}]})])
    record = run_agent(
        _INSTRUCTION,
        executor,
        SkillPlanner(llm),
        sim_demo.MeasuredGraspJudge(backend, float(backend.get_body_pose("book")[2, 3])),
        gate_for_scene(_SCENE),
    )
    after = _checksum(backend)
    assert record.final_success is False
    assert record.retry_ran is False
    assert record.attempts[0].gate["allowed"] is False
    assert record.attempts[0].commands_issued == 0
    assert executor.executed_skills == []
    _assert_unchanged(before, after)


def test_gate_rejects_unreachable_param_with_no_motion(backend) -> None:
    executor = SimSkillExecutor(backend)
    before = _checksum(backend)
    plan = json.dumps({"steps": [{"skill": "approach", "params": {"hover_height_m": 5.0}}]})
    llm = StubLLM([plan])
    record = run_agent(
        _INSTRUCTION,
        executor,
        SkillPlanner(llm),
        sim_demo.MeasuredGraspJudge(backend, float(backend.get_body_pose("book")[2, 3])),
        gate_for_scene(_SCENE),
    )
    after = _checksum(backend)
    assert record.attempts[0].gate["allowed"] is False
    assert record.attempts[0].commands_issued == 0
    assert executor.executed_skills == []
    _assert_unchanged(before, after)


def test_retry_path_is_deterministic() -> None:
    finals = []
    for _ in range(2):
        with SimBackend(_SCENE) as backend:
            record, _, _ = _run_failure_then_retry(backend)
            finals.append((record.final_success, backend.get_body_pose("book").copy()))
    assert finals[0][0] is True and finals[1][0] is True
    np.testing.assert_array_equal(finals[0][1], finals[1][1])


def test_sim_executor_path_opens_no_network(
    backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*args, **kwargs):  # noqa: ANN001, ANN002
        raise AssertionError(f"network access attempted: args={args!r}")

    monkeypatch.setattr(socket.socket, "connect", _fail)
    monkeypatch.setattr(socket, "create_connection", _fail)
    monkeypatch.setattr(urllib.request, "urlopen", _fail)

    record, _, _ = _run_failure_then_retry(backend)
    assert record.final_success is True
