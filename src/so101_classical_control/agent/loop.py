"""The skill loop: plan -> gate -> execute -> judge, with one retry (Issue #54).

Control flow, in order:

1. **Plan.** Ask the planner for a validated plan. A validation error is logged
   and the loop stops with zero commands.
2. **Gate.** Ask the safety gate to check the previewed waypoints. A rejected
   plan is logged and the loop stops with zero commands; nothing is executed.
3. **Execute + judge.** Run every step, capture the camera images, and ask the
   judge for a verdict.
4. **One retry.** If the verdict is a failure, the loop re-plans exactly once,
   gates the new plan again, executes and judges it again, and then stops
   whether the retry succeeded or not.

The trial log records the plan, the gate decision, the judge output, and whether
a retry ran. A gate-rejected or malformed plan records ``commands_issued: 0``.
"""

from __future__ import annotations

import json
from pathlib import Path

from .gate import SafetyGate
from .interfaces import (
    AttemptRecord,
    GateDecision,
    Judge,
    Plan,
    Planner,
    PlanValidationError,
    SkillExecutionError,
    SkillExecutor,
    SkillOutcome,
    TrialRecord,
)

#: File name written by :func:`write_trial`.
TRIAL_FILE_NAME: str = "trial.json"


def _run_plan(
    index: int,
    instruction: str,
    plan: Plan,
    executor: SkillExecutor,
    judge: Judge,
    gate: SafetyGate,
    *,
    retry: bool,
) -> AttemptRecord:
    """Gate, execute, and judge one validated plan; never retries itself."""
    decision: GateDecision = gate.check(plan, executor)
    if not decision.allowed:
        return AttemptRecord(
            index=index,
            plan=plan.to_dict(),
            plan_error=None,
            gate=decision.to_dict(),
            outcomes=(),
            judge=None,
            commands_issued=0,
            retry=retry,
        )

    outcomes: list[SkillOutcome] = []
    commands_issued = 0
    for step in plan.steps:
        commands_issued += 1
        try:
            outcomes.append(executor.execute(step.skill, step.params))
        except SkillExecutionError as error:
            outcomes.append(
                SkillOutcome(skill=step.skill, success=False, detail=f"error: {error}")
            )
            break

    images = executor.capture_images()
    verdict = judge.judge(instruction, images, tuple(outcomes))
    return AttemptRecord(
        index=index,
        plan=plan.to_dict(),
        plan_error=None,
        gate=decision.to_dict(),
        outcomes=tuple(outcome.to_dict() for outcome in outcomes),
        judge=verdict.to_dict(),
        commands_issued=commands_issued,
        retry=retry,
    )


def _invalid_attempt(
    index: int, plan_error: str, *, retry: bool
) -> AttemptRecord:
    """Record an attempt whose plan failed validation (zero commands)."""
    return AttemptRecord(
        index=index,
        plan=None,
        plan_error=plan_error,
        gate=None,
        outcomes=(),
        judge=None,
        commands_issued=0,
        retry=retry,
    )


def _plan_once(
    planner: Planner, instruction: str, index: int, *, retry: bool
) -> tuple[Plan | None, AttemptRecord | None]:
    """Ask the planner for a plan; return ``(plan, None)`` or ``(None, attempt)``."""
    try:
        return planner.plan(instruction), None
    except PlanValidationError as error:
        return None, _invalid_attempt(index, str(error), retry=retry)


def _attempt_is_failure(attempt: AttemptRecord) -> bool:
    """Whether an attempt's judge verdict is a failure (or absent)."""
    judge = attempt.judge
    return judge is None or not bool(judge.get("success"))


def run_agent(
    instruction: str,
    executor: SkillExecutor,
    planner: Planner,
    judge: Judge,
    gate: SafetyGate,
    *,
    out_dir: str | Path | None = None,
    name: str = "trial",
) -> TrialRecord:
    """Plan, gate, execute, judge, and retry once on failure.

    Parameters
    ----------
    instruction
        The language instruction the planner receives.
    executor
        The :class:`~.interfaces.SkillExecutor` that previews and executes skills.
    planner
        The :class:`~.interfaces.Planner` that produces a validated plan.
    judge
        The :class:`~.interfaces.Judge` that reads images and returns a verdict.
    gate
        The :class:`~.gate.SafetyGate` that approves the plan before execution.
    out_dir
        When given, the trial log is written there as ``<name>.json``.
    name
        Base file name of the trial log.

    Returns
    -------
    TrialRecord
        The trial log. It is also written to ``out_dir`` when that is given.
    """
    attempts: list[AttemptRecord] = []

    plan, invalid = _plan_once(planner, instruction, 0, retry=False)
    if invalid is not None:
        attempts.append(invalid)
        record = TrialRecord(
            instruction=instruction,
            attempts=tuple(attempts),
            retry_ran=False,
            final_success=False,
            stopped_reason="plan rejected: invalid LLM output",
        )
        _maybe_write(record, out_dir, name)
        return record

    assert plan is not None
    first = _run_plan(0, instruction, plan, executor, judge, gate, retry=False)
    attempts.append(first)

    if not _attempt_is_failure(first):
        record = TrialRecord(
            instruction=instruction,
            attempts=tuple(attempts),
            retry_ran=False,
            final_success=True,
            stopped_reason="judge reported success",
        )
        _maybe_write(record, out_dir, name)
        return record

    if first.gate is not None and not first.gate.get("allowed", False):
        record = TrialRecord(
            instruction=instruction,
            attempts=tuple(attempts),
            retry_ran=False,
            final_success=False,
            stopped_reason="plan rejected: safety gate",
        )
        _maybe_write(record, out_dir, name)
        return record

    # Exactly one retry: re-plan once, gate again, execute and judge again.
    retry_plan, retry_invalid = _plan_once(planner, instruction, 1, retry=True)
    if retry_invalid is not None:
        attempts.append(retry_invalid)
        record = TrialRecord(
            instruction=instruction,
            attempts=tuple(attempts),
            retry_ran=True,
            final_success=False,
            stopped_reason="retry plan rejected: invalid LLM output",
        )
        _maybe_write(record, out_dir, name)
        return record

    assert retry_plan is not None
    second = _run_plan(1, instruction, retry_plan, executor, judge, gate, retry=True)
    attempts.append(second)

    if second.gate is not None and not second.gate.get("allowed", False):
        stopped_reason = "retry plan rejected: safety gate"
        final_success = False
    elif _attempt_is_failure(second):
        stopped_reason = "retry failed; stopping after one retry"
        final_success = False
    else:
        stopped_reason = "retry succeeded; stopping after one retry"
        final_success = True

    record = TrialRecord(
        instruction=instruction,
        attempts=tuple(attempts),
        retry_ran=True,
        final_success=final_success,
        stopped_reason=stopped_reason,
    )
    _maybe_write(record, out_dir, name)
    return record


def write_trial(
    record: TrialRecord,
    out_dir: str | Path,
    *,
    name: str = "trial",
) -> Path:
    """Write ``record`` as ``<out_dir>/<name>.json`` and return the path."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(record.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def _maybe_write(record: TrialRecord, out_dir: str | Path | None, name: str) -> None:
    """Write the trial log when ``out_dir`` is given."""
    if out_dir is not None:
        write_trial(record, out_dir, name=name)
