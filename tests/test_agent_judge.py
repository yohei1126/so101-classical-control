"""Tests for the judge's strict JSON verdict parsing (Issue #54)."""

from __future__ import annotations

import pytest

from agent_helpers import fixture_images
from so101_classical_control.agent.interfaces import SkillOutcome
from so101_classical_control.agent.judge import LLMJudge, build_judge_prompt, parse_verdict
from so101_classical_control.agent.llm import StubLLM


def test_parse_verdict_success() -> None:
    verdict = parse_verdict('{"success": true, "reason": "sponge on the paper"}')
    assert verdict.success is True
    assert verdict.stage is None
    assert verdict.malformed is False


def test_parse_verdict_failure_with_stage() -> None:
    verdict = parse_verdict(
        '{"success": false, "stage": "place", "reason": "sponge left of paper"}'
    )
    assert verdict.success is False
    assert verdict.stage == "place"
    assert verdict.malformed is False


@pytest.mark.parametrize(
    "text",
    [
        "the sponge looks fine to me",
        '{"success": "yes", "reason": "ok"}',
        '{"reason": "no success field"}',
        '{"success": true}',
        '{"success": true, "reason": 3}',
        '{"success": true, "reason": "ok", "stage": 5}',
        "[1, 2, 3]",
        "{not json}",
    ],
)
def test_parse_verdict_malformed_is_a_failure(text: str) -> None:
    verdict = parse_verdict(text)
    assert verdict.success is False
    assert verdict.malformed is True


def test_judge_prompt_names_images_and_outcomes() -> None:
    outcomes = (SkillOutcome("approach", True, "reached"), SkillOutcome("grasp", False))
    prompt = build_judge_prompt("Move the sponge.", outcomes, fixture_images())
    assert "top_cam" in prompt
    assert "wrist_cam" in prompt
    assert "approach" in prompt
    assert "grasp" in prompt


def test_llm_judge_sends_images_and_parses() -> None:
    llm = StubLLM(['{"success": true, "reason": "sponge on the paper"}'])
    images = fixture_images()
    verdict = LLMJudge(llm).judge("Move the sponge.", images, ())
    assert verdict.success is True
    assert llm.calls[0]["image_keys"] == ("top_cam", "wrist_cam")


def test_llm_judge_malformed_is_never_success() -> None:
    llm = StubLLM(["definitely a success, honest"])
    verdict = LLMJudge(llm).judge("Move the sponge.", fixture_images(), ())
    assert verdict.success is False
    assert verdict.malformed is True
