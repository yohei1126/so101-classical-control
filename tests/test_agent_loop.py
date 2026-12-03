"""Tests for the skill loop and its one-retry rule (Issue #54)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_helpers import fixture_images, load_scenarios
from so101_classical_control.agent.executor import (
    JOINT_LIMIT_VIOLATION_WAYPOINT,
    WORKSPACE_VIOLATION_WAYPOINT,
    FakeSkillExecutor,
)
from so101_classical_control.agent.gate import gate_for_scene
from so101_classical_control.agent.interfaces import (
    SkillExecutionError,
    SkillOutcome,
    TrialRecord,
)
from so101_classical_control.agent.judge import LLMJudge
from so101_classical_control.agent.llm import StubLLM
from so101_classical_control.agent.loop import TRIAL_FILE_NAME, run_agent, write_trial
from so101_classical_control.agent.planner import SkillPlanner
from so101_classical_control.kinematics import ARM_JOINT_NAMES


def _run(scenario: dict, *, previews: dict | None = None, out_dir: Path | None = None):
    llm = StubLLM(scenario["responses"])
    executor = FakeSkillExecutor(
        previews=previews or {},
        images=fixture_images(),
    )
    gate = gate_for_scene()
    record = run_agent(
        scenario["instruction"],
        executor,
        SkillPlanner(llm),
        LLMJudge(llm),
        gate,
        out_dir=out_dir,
    )
    return record, executor, llm


_SCENARIOS = load_scenarios()


def test_success_first_try_does_not_retry(tmp_path: Path) -> None:
    record, executor, _ = _run(_SCENARIOS["success_first_try"], out_dir=tmp_path)
    assert record.final_success is True
    assert record.retry_ran is False
    assert len(record.attempts) == 1
    assert record.attempts[0].commands_issued == 3
    assert executor.executed == ["approach", "grasp", "place"]
    assert (tmp_path / TRIAL_FILE_NAME).is_file()


def test_failure_then_success_retries_once() -> None:
    record, _, _ = _run(_SCENARIOS["failure_then_success"])
    assert record.retry_ran is True
    assert record.final_success is True
    assert len(record.attempts) == 2
    assert record.attempts[0].judge["success"] is False
    assert record.attempts[1].judge["success"] is True
    assert record.attempts[1].retry is True
    assert "retry succeeded" in record.stopped_reason


def test_failure_then_failure_stops_after_one_retry() -> None:
    record, executor, _ = _run(_SCENARIOS["failure_then_failure"])
    assert record.retry_ran is True
    assert record.final_success is False
    assert len(record.attempts) == 2  # exactly one retry, no third attempt
    assert record.attempts[1].retry is True
    assert "stopping after one retry" in record.stopped_reason
    # Each attempt executed its two steps; there is no third attempt.
    assert executor.executed == ["approach", "place", "approach", "place"]


def test_malformed_llm_output_issues_no_commands() -> None:
    record, executor, llm = _run(_SCENARIOS["malformed_llm_output"])
    assert record.final_success is False
    assert record.retry_ran is False
    assert record.attempts[0].plan_error is not None
    assert record.attempts[0].commands_issued == 0
    assert executor.executed == []
    # The planner failed, so the judge was never called.
    assert len(llm.calls) == 1


def test_non_finite_plan_issues_no_commands() -> None:
    # NaN makes the plan invalid, so the loop records a plan error and never
    # touches the executor: no preview and no execute call.
    llm = StubLLM(
        ['{"steps": [{"skill": "approach", "params": {"distance_m": NaN}}]}']
    )
    executor = FakeSkillExecutor(images=fixture_images())
    record = run_agent(
        "Move the sponge onto the paper.",
        executor,
        SkillPlanner(llm),
        LLMJudge(llm),
        gate_for_scene(),
    )
    assert record.final_success is False
    assert record.retry_ran is False
    assert record.attempts[0].plan_error is not None
    assert "non-finite" in record.attempts[0].plan_error
    assert record.attempts[0].commands_issued == 0
    assert executor.calls == []


def test_gate_rejects_missing_gripper_with_zero_commands() -> None:
    waypoint = {name: 0.0 for name in ARM_JOINT_NAMES}
    previews = {"approach": (waypoint,)}
    record, executor, _ = _run(_SCENARIOS["gate_rejects_joint_limit"], previews=previews)
    assert record.attempts[0].gate["allowed"] is False
    assert any("gripper" in v for v in record.attempts[0].gate["violations"])
    assert record.attempts[0].commands_issued == 0
    assert executor.executed == []


def test_malformed_judge_output_is_failure_and_retries() -> None:
    record, _, _ = _run(_SCENARIOS["malformed_judge_output"])
    assert record.attempts[0].judge["malformed"] is True
    assert record.attempts[0].judge["success"] is False
    assert record.retry_ran is True
    assert record.final_success is True


def test_gate_rejects_joint_limit_with_zero_commands() -> None:
    previews = {"approach": (JOINT_LIMIT_VIOLATION_WAYPOINT,)}
    record, executor, _ = _run(_SCENARIOS["gate_rejects_joint_limit"], previews=previews)
    assert record.final_success is False
    assert record.retry_ran is False  # a rejected plan stops; no retry
    assert record.attempts[0].gate["allowed"] is False
    assert record.attempts[0].commands_issued == 0
    assert executor.executed == []  # no command was issued after the rejection
    assert "safety gate" in record.stopped_reason


def test_gate_rejects_workspace_with_zero_commands() -> None:
    previews = {"approach": (WORKSPACE_VIOLATION_WAYPOINT,)}
    record, executor, _ = _run(_SCENARIOS["gate_rejects_workspace"], previews=previews)
    assert record.attempts[0].gate["allowed"] is False
    assert record.attempts[0].commands_issued == 0
    assert executor.executed == []


def test_retry_plan_that_is_gate_rejected_stops() -> None:
    # First attempt fails at the judge; the retry re-plans into a workspace
    # violation, which the gate rejects. The loop stops with no third attempt.
    responses = [
        '{"steps": [{"skill": "approach", "params": {}}]}',
        '{"success": false, "reason": "missed"}',
        '{"steps": [{"skill": "approach", "params": {}}]}',
    ]
    llm = StubLLM(responses)
    calls = {"n": 0}

    class _FlakyExecutor(FakeSkillExecutor):
        def joint_targets_preview(self, skill, params):  # noqa: ANN001
            calls["n"] += 1
            if calls["n"] >= 2:
                return (WORKSPACE_VIOLATION_WAYPOINT,)
            return super().joint_targets_preview(skill, params)

    executor = _FlakyExecutor(images=fixture_images())
    record = run_agent(
        "Move the sponge onto the paper.",
        executor,
        SkillPlanner(llm),
        LLMJudge(llm),
        gate_for_scene(),
    )
    assert len(record.attempts) == 2
    assert record.attempts[1].gate["allowed"] is False
    assert record.attempts[1].commands_issued == 0
    assert record.final_success is False
    assert "retry plan rejected" in record.stopped_reason
    assert executor.executed == ["approach"]  # only the first attempt executed


def test_retry_plan_invalid_stops() -> None:
    responses = [
        '{"steps": [{"skill": "approach", "params": {}}]}',
        '{"success": false, "reason": "missed"}',
        "this retry text is not json",
    ]
    llm = StubLLM(responses)
    executor = FakeSkillExecutor(images=fixture_images())
    record = run_agent(
        "Move the sponge onto the paper.",
        executor,
        SkillPlanner(llm),
        LLMJudge(llm),
        gate_for_scene(),
    )
    assert record.retry_ran is True
    assert record.attempts[1].plan_error is not None
    assert record.attempts[1].commands_issued == 0
    assert record.final_success is False


def test_skill_execution_error_is_recorded_as_failure() -> None:
    class _RaisingExecutor(FakeSkillExecutor):
        def execute(self, skill, params):  # noqa: ANN001
            if skill == "grasp":
                raise SkillExecutionError("gripper jammed")
            return super().execute(skill, params)

    llm = StubLLM(
        [
            '{"steps": [{"skill": "approach", "params": {}}, '
            '{"skill": "grasp", "params": {}}]}',
            '{"success": false, "reason": "grasp failed"}',
            '{"steps": [{"skill": "approach", "params": {}}, '
            '{"skill": "grasp", "params": {}}]}',
            '{"success": false, "reason": "grasp failed again"}',
        ]
    )
    executor = _RaisingExecutor(images=fixture_images())
    record = run_agent(
        "Move the sponge.",
        executor,
        SkillPlanner(llm),
        LLMJudge(llm),
        gate_for_scene(),
    )
    outcomes = record.attempts[0].outcomes
    assert outcomes[-1]["skill"] == "grasp"
    assert outcomes[-1]["success"] is False
    assert "error" in outcomes[-1]["detail"]
    assert record.final_success is False


def test_trial_record_is_json_serializable_and_written(tmp_path: Path) -> None:
    record, _, _ = _run(_SCENARIOS["failure_then_success"], out_dir=tmp_path)
    path = write_trial(record, tmp_path, name="trial")
    assert path == tmp_path / "trial.json"
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "agent-trial/1"
    assert loaded["retry_ran"] is True
    assert loaded["final_success"] is True
    assert len(loaded["attempts"]) == 2
    for attempt in loaded["attempts"]:
        assert "plan" in attempt
        assert "gate" in attempt
        assert "judge" in attempt
        assert "retry" in attempt
        assert "commands_issued" in attempt


def test_run_agent_without_out_dir_writes_nothing(tmp_path: Path) -> None:
    before = set(tmp_path.iterdir())
    _run(_SCENARIOS["success_first_try"])
    assert set(tmp_path.iterdir()) == before


def test_trial_record_to_dict_roundtrip() -> None:
    record, _, _ = _run(_SCENARIOS["success_first_try"])
    assert isinstance(record, TrialRecord)
    payload = record.to_dict()
    assert payload["final_success"] is True
    assert payload["attempts"][0]["commands_issued"] == 3
    # JSON-serializable: no arrays or dataclasses leak through.
    json.dumps(payload)


def test_outcome_object_passthrough() -> None:
    llm = StubLLM(
        [
            '{"steps": [{"skill": "approach", "params": {}}, '
            '{"skill": "grasp", "params": {}}, '
            '{"skill": "place", "params": {}}]}',
            '{"success": true, "reason": "done"}',
        ]
    )
    executor = FakeSkillExecutor(
        outcomes={"grasp": [SkillOutcome("grasp", True, "closed", stage="grasp")]},
        images=fixture_images(),
    )
    record = run_agent(
        "Move the sponge.",
        executor,
        SkillPlanner(llm),
        LLMJudge(llm),
        gate_for_scene(),
    )
    grasp_outcome = record.attempts[0].outcomes[1]
    assert grasp_outcome["stage"] == "grasp"
    assert grasp_outcome["detail"] == "closed"


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_instruction_is_a_plan_error(bad: str) -> None:
    record = run_agent(
        bad,
        FakeSkillExecutor(images=fixture_images()),
        SkillPlanner(StubLLM([])),
        LLMJudge(StubLLM([])),
        gate_for_scene(),
    )
    assert record.final_success is False
    assert record.attempts[0].plan_error is not None
    assert record.attempts[0].commands_issued == 0
