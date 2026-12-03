"""Planner: a prompt template plus strict validation of the LLM's JSON (Issue #54).

The LLM returns free text. :class:`SkillPlanner` extracts the JSON object from
it, validates it against a small fixed schema, and only then produces a
:class:`~.interfaces.Plan`. Anything unexpected is a
:class:`~.interfaces.PlanValidationError`, which the loop treats as a rejected
plan: it logs the error and issues no command.

Accepted shape::

    {"steps": [{"skill": "approach", "params": {...}}, ...]}

Rules, each enforced with an explicit message:

* the top level is an object with exactly one key, ``steps``;
* ``steps`` is a non-empty list of at most :data:`MAX_PLAN_STEPS` objects;
* every step has exactly ``skill`` and ``params``; ``params`` is an object with
  string keys and JSON-scalar values (str, number, bool, or null);
* every numeric parameter is finite: ``NaN`` and ``Infinity`` from ``json.loads``
  are rejected, so no non-finite value can reach an executor;
* every ``skill`` is in :data:`SKILL_NAMES`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any, Final, NoReturn

from .interfaces import (
    MAX_PLAN_STEPS,
    SKILL_NAMES,
    LLMClient,
    Plan,
    PlanValidationError,
    SkillStep,
)

#: Prompt template sent to the LLM. It names the skills, forbids extras, and
#: forbids any joint or torque command: the model may only choose skills and
#: small parameters.
PROMPT_TEMPLATE: Final[str] = (
    "You are planning a robot arm skill sequence for this instruction:\n"
    "{instruction}\n\n"
    "Allowed skills: {skills}.\n"
    "Return ONLY a JSON object of the form "
    '{{"steps": [{{"skill": "<name>", "params": {{...}}}}, ...]}}.\n'
    "Rules: use only the allowed skill names; at most {max_steps} steps; each "
    "step has exactly the keys 'skill' and 'params'; params is a flat object of "
    'string keys and scalar values (string, number, bool, or null). Do not emit '
    "joint angles, torques, velocities, or any key other than 'skill' and "
    "'params'. No prose, no markdown, JSON only."
)

#: Keys a step object must contain, and no others.
_STEP_KEYS: Final[frozenset[str]] = frozenset({"skill", "params"})


def build_prompt(instruction: str) -> str:
    """Return the planner prompt for one instruction."""
    return PROMPT_TEMPLATE.format(
        instruction=instruction.strip(),
        skills=", ".join(SKILL_NAMES),
        max_steps=MAX_PLAN_STEPS,
    )


def _strip_code_fence(text: str) -> str:
    """Remove a leading ```json / ``` fence and a trailing ``` if present."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_json_object(text: str) -> str:
    """Return the outermost ``{...}`` span of ``text`` or raise."""
    candidate = _strip_code_fence(text)
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise PlanValidationError("LLM output contains no JSON object")
    return candidate[start : end + 1]


def _reject_constant(value: str) -> NoReturn:
    """Reject the non-finite ``NaN``/``Infinity`` literals ``json`` accepts."""
    raise PlanValidationError(
        f"non-finite number {value!r} is not allowed in plan parameters"
    )


def _is_scalar(value: Any) -> bool:
    """Whether ``value`` is a finite JSON scalar the parameters may carry."""
    if value is None or isinstance(value, str | bool | int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def parse_plan(text: str) -> Plan:
    """Parse and strictly validate an LLM response into a :class:`Plan`."""
    raw = _extract_json_object(text)
    try:
        loaded = json.loads(raw, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        raise PlanValidationError(f"LLM output is not valid JSON: {error.msg}") from error
    if not isinstance(loaded, dict):
        raise PlanValidationError("LLM plan must be a JSON object")
    extra_top = set(loaded) - {"steps"}
    if extra_top:
        raise PlanValidationError(f"unexpected top-level keys: {sorted(extra_top)}")
    if "steps" not in loaded:
        raise PlanValidationError("LLM plan has no 'steps' key")
    steps_raw = loaded["steps"]
    if not isinstance(steps_raw, list):
        raise PlanValidationError("'steps' must be a list")
    if not steps_raw:
        raise PlanValidationError("'steps' must not be empty")
    if len(steps_raw) > MAX_PLAN_STEPS:
        raise PlanValidationError(
            f"plan has {len(steps_raw)} steps; at most {MAX_PLAN_STEPS} allowed"
        )

    steps: list[SkillStep] = []
    for index, step_raw in enumerate(steps_raw):
        if not isinstance(step_raw, dict):
            raise PlanValidationError(f"step {index} is not an object")
        keys = set(step_raw)
        if keys != set(_STEP_KEYS):
            raise PlanValidationError(
                f"step {index} must have exactly {sorted(_STEP_KEYS)}, got {sorted(keys)}"
            )
        skill = step_raw["skill"]
        if not isinstance(skill, str):
            raise PlanValidationError(f"step {index} 'skill' must be a string")
        if skill not in SKILL_NAMES:
            raise PlanValidationError(
                f"step {index} has unknown skill {skill!r}; "
                f"allowed: {', '.join(SKILL_NAMES)}"
            )
        params = step_raw["params"]
        if not isinstance(params, dict):
            raise PlanValidationError(f"step {index} 'params' must be an object")
        for key, value in params.items():
            if not isinstance(key, str):
                raise PlanValidationError(f"step {index} has a non-string parameter name")
            if not _is_scalar(value):
                raise PlanValidationError(
                    f"step {index} parameter {key!r} must be a scalar, got "
                    f"{type(value).__name__}"
                )
        steps.append(SkillStep(skill=skill, params=dict(params)))
    return Plan(steps=tuple(steps))


class SkillPlanner:
    """Ask an :class:`~.interfaces.LLMClient` for a plan and validate it.

    The planner is the object the loop calls; it never lets an invalid plan
    reach execution because :func:`parse_plan` raises first.
    """

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def plan(self, instruction: str) -> Plan:
        """Return a validated plan, or raise :class:`PlanValidationError`."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise PlanValidationError("instruction must be a non-empty string")
        response = self._llm.complete(build_prompt(instruction))
        return parse_plan(response)


def plan_from_params(steps: list[Mapping[str, Any]]) -> Plan:
    """Build a :class:`Plan` from already-structured steps, validating them.

    Used by tests and the offline demo to describe plans without round-tripping
    through JSON text. Raises :class:`PlanValidationError` on the same rules.
    """
    return parse_plan(json.dumps({"steps": [dict(step) for step in steps]}))
