"""LLM plans, safety-gates, and visually judges a named-skill sequence (Issue #54).

The package is deliberately independent of the concrete skill implementations
in a sibling change: it defines its own :class:`~.interfaces.SkillExecutor`
Protocol, so a later adapter can bind it to those skills without importing this
package from there.

The LLM never commands joints or torque. It returns skill names and small,
validated parameters as data. A :class:`~.gate.SafetyGate` checks the joint-space
waypoints a skill *would* command before any command is issued, and
:func:`~.loop.run_agent` stops after at most one retry.

Public entry points:

- :class:`~.interfaces.SkillExecutor`, :class:`~.interfaces.LLMClient`
- :class:`~.gate.SafetyGate`
- :class:`~.planner.SkillPlanner`, :class:`~.judge.LLMJudge`
- :class:`~.llm.StubLLM`, :class:`~.llm.GeminiClient`
- :class:`~.executor.FakeSkillExecutor`
- :func:`~.loop.run_agent`, :func:`~.loop.write_trial`
"""

from .executor import FakeSkillExecutor
from .gate import SafetyGate, gate_for_scene
from .interfaces import (
    SKILL_NAMES,
    TRIAL_SCHEMA_VERSION,
    AttemptRecord,
    GateDecision,
    Judge,
    JudgeVerdict,
    LLMClient,
    Plan,
    Planner,
    PlanValidationError,
    SkillExecutionError,
    SkillExecutor,
    SkillOutcome,
    SkillStep,
    TrialRecord,
)
from .judge import LLMJudge
from .llm import GeminiClient, StubLLM
from .loop import run_agent, write_trial
from .planner import SkillPlanner, parse_plan
from .sim_executor import SIM_SKILL_NAMES, SimSkillExecutor
from .workspace import DEFAULT_WORKSPACE, WorkspaceBounds

__all__ = [
    "DEFAULT_WORKSPACE",
    "SKILL_NAMES",
    "TRIAL_SCHEMA_VERSION",
    "AttemptRecord",
    "FakeSkillExecutor",
    "GateDecision",
    "GeminiClient",
    "Judge",
    "JudgeVerdict",
    "LLMClient",
    "LLMJudge",
    "Plan",
    "PlanValidationError",
    "Planner",
    "SafetyGate",
    "SIM_SKILL_NAMES",
    "SimSkillExecutor",
    "SkillExecutionError",
    "SkillExecutor",
    "SkillOutcome",
    "SkillPlanner",
    "SkillStep",
    "StubLLM",
    "TrialRecord",
    "WorkspaceBounds",
    "gate_for_scene",
    "parse_plan",
    "run_agent",
    "write_trial",
]
