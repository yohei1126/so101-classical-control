"""Tests for the planner's strict JSON validation (Issue #54)."""

from __future__ import annotations

import math

import pytest

from agent_helpers import load_scenarios
from so101_classical_control.agent.interfaces import (
    MAX_PLAN_STEPS,
    SKILL_NAMES,
    PlanValidationError,
    SkillStep,
)
from so101_classical_control.agent.llm import StubLLM
from so101_classical_control.agent.planner import (
    SkillPlanner,
    _is_scalar,
    build_prompt,
    parse_plan,
    plan_from_params,
)


def test_parse_accepts_all_named_skills() -> None:
    text = (
        '{"steps": ['
        '{"skill": "approach", "params": {"target": "sponge"}},'
        '{"skill": "push", "params": {"distance_m": 0.05}},'
        '{"skill": "grasp", "params": {"force": 0.5}},'
        '{"skill": "place", "params": {"target": "paper"}}]}'
    )
    plan = parse_plan(text)
    assert [step.skill for step in plan.steps] == list(SKILL_NAMES)
    assert isinstance(plan.steps[0], SkillStep)
    assert plan.steps[1].params == {"distance_m": 0.05}


def test_parse_tolerates_markdown_fence_and_prose() -> None:
    body = '{"steps": [{"skill": "approach", "params": {}}]}'
    text = f"Here is the plan:\n```json\n{body}\n```\n"
    plan = parse_plan(text)
    assert plan.steps[0].skill == "approach"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("there is no json here", "no JSON object"),
        ('{"steps": []}', "must not be empty"),
        ('{"steps": [{"skill": "fly", "params": {}}]}', "unknown skill"),
        ('{"steps": [{"skill": "approach"}]}', "exactly"),
        (
            '{"steps": [{"skill": "approach", "params": {}, "extra": 1}]}',
            "exactly",
        ),
        ('{"steps": [{"skill": "approach", "params": []}]}', "must be an object"),
        ('{"steps": [{"skill": "approach", "params": {"x": {"nested": 1}}}]}', "scalar"),
        ('{"steps": [{"skill": "approach", "params": {}}], "note": "x"}', "top-level"),
        ('{"notsteps": []}', "top-level"),
        ('{"steps": "approach"}', "must be a list"),
        ("not json", "no JSON object"),
        ('{"steps": [{"skill": 3, "params": {}}]}', "must be a string"),
    ],
)
def test_parse_rejects_invalid_plans(text: str, match: str) -> None:
    with pytest.raises(PlanValidationError, match=match):
        parse_plan(text)


def test_parse_rejects_too_many_steps() -> None:
    steps = ",".join('{"skill": "approach", "params": {}}' for _ in range(MAX_PLAN_STEPS + 1))
    with pytest.raises(PlanValidationError, match="at most"):
        parse_plan(f'{{"steps": [{steps}]}}')


def test_prompt_names_allowed_skills_only() -> None:
    prompt = build_prompt("Move the sponge onto the paper.")
    for skill in SKILL_NAMES:
        assert skill in prompt
    assert "joint" in prompt.lower()  # explicitly forbids joint/torque output
    assert str(MAX_PLAN_STEPS) in prompt


def test_skill_planner_uses_llm_and_validates() -> None:
    llm = StubLLM(['{"steps": [{"skill": "approach", "params": {}}]}'])
    plan = SkillPlanner(llm).plan("Move the sponge onto the paper.")
    assert plan.steps[0].skill == "approach"
    assert llm.calls[0]["image_keys"] == ()


def test_skill_planner_rejects_empty_instruction() -> None:
    with pytest.raises(PlanValidationError, match="non-empty"):
        SkillPlanner(StubLLM([])).plan("   ")


def test_skill_planner_propagates_malformed_output() -> None:
    scenario = load_scenarios()["malformed_llm_output"]
    llm = StubLLM(scenario["responses"])
    with pytest.raises(PlanValidationError):
        SkillPlanner(llm).plan(scenario["instruction"])


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_parse_rejects_non_finite_json_constants(literal: str) -> None:
    text = f'{{"steps": [{{"skill": "approach", "params": {{"distance_m": {literal}}}}}]}}'
    with pytest.raises(PlanValidationError, match="non-finite"):
        parse_plan(text)


def test_is_scalar_rejects_non_finite_floats() -> None:
    assert _is_scalar(1.0)
    assert _is_scalar(1)
    assert _is_scalar("x")
    assert _is_scalar(None)
    assert not _is_scalar(math.nan)
    assert not _is_scalar(math.inf)
    assert not _is_scalar(-math.inf)


def test_plan_from_params_rejects_non_finite_values() -> None:
    with pytest.raises(PlanValidationError, match="non-finite"):
        plan_from_params([{"skill": "approach", "params": {"distance_m": math.nan}}])
    with pytest.raises(PlanValidationError, match="non-finite"):
        plan_from_params([{"skill": "approach", "params": {"distance_m": math.inf}}])
