"""Multimodal judge: read the camera images and decide success/failure (Issue #54).

The judge sends ``top_cam`` and/or ``wrist_cam`` images plus the instruction and
the executed outcomes to an :class:`~.interfaces.LLMClient`, and parses a strict
JSON verdict::

    {"success": true|false, "stage": "<optional>", "reason": "<short text>"}

A malformed response is treated as a **failure** (``JudgeVerdict.malformed``),
never as a success, so a broken judge can never turn a failed attempt into a
pass.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final

import numpy as np

from .interfaces import JudgeVerdict, LLMClient, SkillOutcome

#: Prompt template for the judge. ``{images}`` names the attached cameras.
JUDGE_PROMPT_TEMPLATE: Final[str] = (
    "You are judging whether a robot arm completed this instruction:\n"
    "{instruction}\n\n"
    "Executed skills and their reported outcomes:\n{outcomes}\n\n"
    "Attached images: {images}.\n"
    'Return ONLY JSON of the form {{"success": true|false, "stage": '
    '"<optional short label>", "reason": "<short text>"}}. Be conservative: if '
    "you cannot see the goal achieved, return success=false. JSON only."
)


def _format_outcomes(outcomes: tuple[SkillOutcome, ...]) -> str:
    """Render the executed outcomes as a compact bullet list."""
    if not outcomes:
        return "(none)"
    return "\n".join(
        f"- {item.skill}: success={item.success}"
        + (f" stage={item.stage}" if item.stage else "")
        + (f" ({item.detail})" if item.detail else "")
        for item in outcomes
    )


def parse_verdict(text: str) -> JudgeVerdict:
    """Parse a strict JSON judge response; malformed input becomes a failure."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return JudgeVerdict(
            success=False, reason="judge output contains no JSON object", malformed=True
        )
    try:
        loaded = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return JudgeVerdict(success=False, reason="judge output is not valid JSON", malformed=True)
    if not isinstance(loaded, dict):
        return JudgeVerdict(success=False, reason="judge output is not an object", malformed=True)
    success = loaded.get("success")
    reason = loaded.get("reason")
    stage = loaded.get("stage")
    if not isinstance(success, bool):
        return JudgeVerdict(
            success=False, reason="judge 'success' is missing or not a bool", malformed=True
        )
    if not isinstance(reason, str):
        return JudgeVerdict(
            success=False, reason="judge 'reason' is missing or not a string", malformed=True
        )
    if stage is not None and not isinstance(stage, str):
        return JudgeVerdict(
            success=False, reason="judge 'stage' is present but not a string", malformed=True
        )
    return JudgeVerdict(success=success, reason=reason, stage=stage)


def build_judge_prompt(
    instruction: str,
    outcomes: tuple[SkillOutcome, ...],
    images: Mapping[str, np.ndarray],
) -> str:
    """Return the judge prompt, naming the attached cameras."""
    return JUDGE_PROMPT_TEMPLATE.format(
        instruction=instruction.strip(),
        outcomes=_format_outcomes(outcomes),
        images=", ".join(sorted(images)) or "(none)",
    )


class LLMJudge:
    """Send images and outcomes to an LLM and parse a strict JSON verdict."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def judge(
        self,
        instruction: str,
        images: Mapping[str, np.ndarray],
        outcomes: tuple[SkillOutcome, ...],
    ) -> JudgeVerdict:
        """Return the parsed verdict (malformed responses are failures)."""
        prompt = build_judge_prompt(instruction, outcomes, images)
        response = self._llm.complete(prompt, images=dict(images))
        return parse_verdict(response)
