"""Protocols and value types shared by the offline skill loop (Issue #54).

Nothing here imports MuJoCo, a network library, or a hardware library. The LLM
and the planner only ever produce *data*: skill names and small validated
parameters. Joint commands are produced by a :class:`SkillExecutor`, and only
after :class:`~.gate.SafetyGate` has approved the plan.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np

#: Skill names the planner may emit. ``approach``, ``push``, ``grasp`` and
#: ``place`` are the task primitives; a plan is a sequence of these.
SKILL_NAMES: Final[tuple[str, ...]] = ("approach", "push", "grasp", "place")

#: Version tag written into every trial log.
TRIAL_SCHEMA_VERSION: Final[str] = "agent-trial/1"

#: Upper bound on plan length. A longer plan is rejected before execution.
MAX_PLAN_STEPS: Final[int] = 8


class PlanValidationError(ValueError):
    """The LLM output is not a valid plan and must never be executed."""


class SkillExecutionError(RuntimeError):
    """An executor could not run a skill; the attempt is recorded as failed."""


@dataclass(frozen=True)
class SkillStep:
    """One planned step: a skill name plus validated, JSON-safe parameters."""

    skill: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {"skill": self.skill, "params": dict(self.params)}


@dataclass(frozen=True)
class Plan:
    """An ordered list of :class:`SkillStep` values drawn from known skills."""

    steps: tuple[SkillStep, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return ``{"steps": [...]}``, the same shape the LLM must produce."""
        return {"steps": [step.to_dict() for step in self.steps]}


@dataclass(frozen=True)
class SkillOutcome:
    """What one skill execution reported."""

    skill: str
    success: bool
    detail: str = ""
    stage: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "skill": self.skill,
            "success": self.success,
            "detail": self.detail,
            "stage": self.stage,
        }


@dataclass(frozen=True)
class JudgeVerdict:
    """Result of the multimodal judge.

    ``malformed`` marks an unparseable judge response. Such a verdict is
    reported as a failure, never as a success.
    """

    success: bool
    reason: str
    stage: str | None = None
    malformed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "success": self.success,
            "reason": self.reason,
            "stage": self.stage,
            "malformed": self.malformed,
        }


@dataclass(frozen=True)
class GateDecision:
    """The safety gate's verdict on a plan, before any command is issued."""

    allowed: bool
    reason: str
    violations: tuple[str, ...] = ()
    checked_steps: int = 0
    checked_waypoints: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "violations": list(self.violations),
            "checked_steps": self.checked_steps,
            "checked_waypoints": self.checked_waypoints,
        }


@dataclass(frozen=True)
class AttemptRecord:
    """One plan attempt: its plan, gate decision, executions, and verdict.

    ``plan`` is ``None`` when the LLM output failed validation. ``gate`` is
    ``None`` when there was no valid plan to check. ``commands_issued`` counts
    skill executions (the only path to a joint command), so a rejected plan
    records zero.
    """

    index: int
    plan: dict[str, Any] | None
    plan_error: str | None
    gate: dict[str, Any] | None
    outcomes: tuple[dict[str, Any], ...]
    judge: dict[str, Any] | None
    commands_issued: int
    retry: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "index": self.index,
            "plan": self.plan,
            "plan_error": self.plan_error,
            "gate": self.gate,
            "outcomes": list(self.outcomes),
            "judge": self.judge,
            "commands_issued": self.commands_issued,
            "retry": self.retry,
        }


@dataclass(frozen=True)
class TrialRecord:
    """The full JSON-serializable trial log written to a directory."""

    instruction: str
    attempts: tuple[AttemptRecord, ...]
    retry_ran: bool
    final_success: bool
    stopped_reason: str
    schema_version: str = TRIAL_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "schema_version": self.schema_version,
            "instruction": self.instruction,
            "retry_ran": self.retry_ran,
            "final_success": self.final_success,
            "stopped_reason": self.stopped_reason,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }


@runtime_checkable
class SkillExecutor(Protocol):
    """The only thing the loop may use to move the robot.

    An executor exposes the skills it implements, the joint-space waypoints a
    skill *would* command (for the gate, without moving anything), a call that
    actually executes a skill, and the camera images the judge reads.
    """

    @property
    def skill_names(self) -> tuple[str, ...]:
        """Names of the skills this executor implements."""
        ...

    def joint_targets_preview(
        self, skill: str, params: Mapping[str, Any]
    ) -> tuple[Mapping[str, float], ...]:
        """Return the joint-space waypoints ``skill`` would command.

        This is a pure query: it must not command joints, torque, or motion.
        Each waypoint maps joint name to a target in radians.
        """
        ...

    def execute(self, skill: str, params: Mapping[str, Any]) -> SkillOutcome:
        """Execute ``skill`` with ``params`` and report the outcome."""
        ...

    def capture_images(self) -> dict[str, np.ndarray]:
        """Return RGB images keyed by camera name (``top_cam``/``wrist_cam``)."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """A text (and optional image) completion source.

    The concrete adapters are :class:`~.llm.StubLLM` for tests and CI and
    :class:`~.llm.GeminiClient` for an opt-in REST call. The loop never gives an
    LLM a joint command path.
    """

    def complete(
        self,
        prompt: str,
        images: Mapping[str, np.ndarray] | None = None,
    ) -> str:
        """Return the model's text response, optionally conditioned on images."""
        ...


@runtime_checkable
class Planner(Protocol):
    """Turns one language instruction into a validated :class:`Plan`."""

    def plan(self, instruction: str) -> Plan:
        """Return a plan, or raise :class:`PlanValidationError` for bad output."""
        ...


@runtime_checkable
class Judge(Protocol):
    """Looks at camera images and the executed outcomes and judges success."""

    def judge(
        self,
        instruction: str,
        images: Mapping[str, np.ndarray],
        outcomes: tuple[SkillOutcome, ...],
    ) -> JudgeVerdict:
        """Return a success/failure verdict."""
        ...
