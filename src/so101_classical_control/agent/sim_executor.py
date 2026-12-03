"""Bind the gated LLM skill loop (Issue #54) to the simulated skills (Issue #53).

:class:`SimSkillExecutor` implements the
:class:`~so101_classical_control.agent.interfaces.SkillExecutor` Protocol on top of
a :class:`~so101_classical_control.sim.SimBackend` and the classical push-then-grasp
skills. One :func:`~so101_classical_control.agent.loop.run_agent` call therefore
runs ``plan -> gate -> execute -> judge -> one retry`` against the real simulation
and the push-then-grasp scene.

Invariants kept by this adapter:

* :attr:`SimSkillExecutor.skill_names` advertises only ``("approach", "push",
  "grasp")``. There is no ``place`` skill, so the safety gate rejects a ``place``
  step because the executor does not implement it.
* :meth:`SimSkillExecutor.joint_targets_preview` reuses each skill's pure
  :meth:`~so101_classical_control.skills.base.Skill.plan` and returns the
  commanded IK segment endpoints. It commands no joints, steps no physics, and
  changes neither the book pose nor ``backend.time_s``. The preview endpoints are
  the segment targets, not every ``0.02 s`` trajectory sample.
* :meth:`SimSkillExecutor.execute` runs the concrete skill and maps its measured
  :class:`~so101_classical_control.skills.base.SkillResult` to a
  :class:`~so101_classical_control.agent.interfaces.SkillOutcome`. An unreachable
  IK or a skill failure becomes a failed outcome; it is never reported as success.
  An unexpected ``ValueError`` from the backend (for example a negative duration
  that reached ``SimBackend.step``) is re-raised as a
  :class:`~so101_classical_control.agent.interfaces.SkillExecutionError`, so a
  missed range becomes a recorded failed attempt instead of crashing the loop.
* Parameters are a flat mapping of JSON scalars. An empty mapping uses the skill's
  defaults. A name the skill does not accept, a value of the wrong type, a
  negative duration or hold time, or an ``n_waypoints`` below the push skill's
  minimum of 2 makes the adapter fail closed by raising
  :class:`~so101_classical_control.agent.interfaces.SkillExecutionError` while
  building the params. Because the preview builds the same params, an invalid
  value also makes the preview fail, so the gate rejects the whole plan with
  zero commands issued. Tuple-valued skill fields such as
  ``ApproachParams.target_pinch_m`` are not accepted, because the planner only
  emits JSON scalars.

Preview versus execute state
----------------------------

The gate previews every step of a plan *before* any step executes, so a later
skill (``push`` or ``grasp``) is planned from the backend state at preview time:
for a whole-plan pre-execution gate, the initial book pose and arm
configuration. :meth:`execute` then calls ``Skill.plan`` again after earlier
skills have moved the arm and the book, so its commanded waypoints can differ
from what the gate checked. This is a documented gap, not a defect that is
hidden: the gate is a joint-limit and workspace check on each skill's IK
endpoints from the state it sees, not a simulation of contact physics. The tests
measure the gap on this scene (``grasp`` previewed at the start versus after
``approach -> push``) and confirm that a post-skill preview matches the fresh
plan the following execute would use.

The grasp is a classical simulation stand-in for the ACT policy used on the
physical arm. This is not a robot result.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

import numpy as np

from ..sim import SimBackend
from ..skills import (
    ApproachParams,
    ApproachSkill,
    GraspParams,
    GraspSkill,
    PushParams,
    PushSkill,
)
from ..skills.base import DEFAULT_DT_S
from .interfaces import SkillExecutionError, SkillOutcome

__all__ = ["SIM_SKILL_NAMES", "SimSkillExecutor"]

#: Skills this adapter implements. There is deliberately no ``place``.
SIM_SKILL_NAMES: Final[tuple[str, ...]] = ("approach", "push", "grasp")

#: Time step, seconds, used to digitise the executed joint trajectory.
DEFAULT_EXECUTOR_DT_S: Final[float] = DEFAULT_DT_S

#: Accepted float-valued parameter names, per skill.
_FLOAT_PARAMS: Final[Mapping[str, frozenset[str]]] = {
    "approach": frozenset({"hover_height_m", "tilt_rad", "duration_s"}),
    "push": frozenset(
        {
            "overhang_m",
            "tilt_rad",
            "pre_height_m",
            "retract_height_m",
            "descent_duration_s",
            "push_step_duration_s",
            "retract_duration_s",
        }
    ),
    "grasp": frozenset(
        {
            "jaw_y_offset_m",
            "roll_rad",
            "tilt_rad",
            "pregrasp_height_m",
            "lift_height_m",
            "hold_s",
            "descent_duration_s",
            "close_duration_s",
            "lift_duration_s",
        }
    ),
}

#: Accepted integer-valued parameter names, per skill.
_INT_PARAMS: Final[Mapping[str, frozenset[str]]] = {
    "approach": frozenset(),
    "push": frozenset({"n_waypoints"}),
    "grasp": frozenset(),
}

#: Accepted boolean-valued parameter names, per skill.
_BOOL_PARAMS: Final[Mapping[str, frozenset[str]]] = {
    "approach": frozenset(),
    "push": frozenset(),
    "grasp": frozenset({"in_place"}),
}

#: Float parameters that are durations or hold times, seconds. These must be
#: non-negative: a negative value would make ``SimBackend.step`` raise, and the
#: trajectory builder would otherwise quietly clamp it to two steps. Zero stays
#: allowed because ``step(0)`` is a legal no-op.
_NON_NEGATIVE_FLOAT_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "duration_s",
        "hold_s",
        "descent_duration_s",
        "push_step_duration_s",
        "retract_duration_s",
        "close_duration_s",
        "lift_duration_s",
    }
)

#: Minimum accepted value for integer parameters. ``n_waypoints`` must be at
#: least 2, the minimum the push skill uses; a smaller value would be silently
#: clamped and the preview would not reflect the command.
_MIN_INT_PARAMS: Final[Mapping[str, int]] = {"n_waypoints": 2}


def _is_number(value: Any) -> bool:
    """Whether ``value`` is a non-bool int or float (JSON numeric scalar)."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _coerce_float(skill: str, name: str, value: Any) -> float:
    """Return ``value`` as a finite float or raise a fail-closed error."""
    if not _is_number(value):
        raise SkillExecutionError(
            f"skill {skill!r} parameter {name!r} must be a number, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise SkillExecutionError(
            f"skill {skill!r} parameter {name!r} must be finite, got {value!r}"
        )
    return number


def _coerce_int(skill: str, name: str, value: Any) -> int:
    """Return ``value`` as an int (accepting integral floats) or raise."""
    if _is_number(value):
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return int(number)
    raise SkillExecutionError(
        f"skill {skill!r} parameter {name!r} must be an integer, got {value!r}"
    )


def _coerce_bool(skill: str, name: str, value: Any) -> bool:
    """Return ``value`` as a bool or raise a fail-closed error."""
    if isinstance(value, bool):
        return value
    raise SkillExecutionError(
        f"skill {skill!r} parameter {name!r} must be a bool, got {type(value).__name__}"
    )


def _build_params(skill: str, params: Mapping[str, Any]) -> Any:
    """Map a flat scalar parameter mapping onto the skill's Params dataclass.

    An empty mapping yields the skill's defaults. Unknown names or wrong value
    types raise :class:`SkillExecutionError`, so the adapter fails closed.
    """
    if not isinstance(params, Mapping):
        raise SkillExecutionError(f"skill {skill!r} parameters must be a mapping")

    allowed_float = _FLOAT_PARAMS[skill]
    allowed_int = _INT_PARAMS[skill]
    allowed_bool = _BOOL_PARAMS[skill]
    unknown = sorted(set(params) - allowed_float - allowed_int - allowed_bool)
    if unknown:
        raise SkillExecutionError(
            f"skill {skill!r} does not accept parameter(s): {', '.join(unknown)}"
        )

    values: dict[str, float | int | bool] = {}
    for name, value in params.items():
        if name in allowed_bool:
            values[name] = _coerce_bool(skill, name, value)
        elif name in allowed_int:
            number = _coerce_int(skill, name, value)
            minimum = _MIN_INT_PARAMS.get(name)
            if minimum is not None and number < minimum:
                raise SkillExecutionError(
                    f"skill {skill!r} parameter {name!r} must be at least {minimum}, "
                    f"got {number}"
                )
            values[name] = number
        else:
            number = _coerce_float(skill, name, value)
            if name in _NON_NEGATIVE_FLOAT_PARAMS and number < 0.0:
                raise SkillExecutionError(
                    f"skill {skill!r} parameter {name!r} must be non-negative, got {number}"
                )
            values[name] = number

    if skill == "approach":
        return ApproachParams(**values)
    if skill == "push":
        return PushParams(**values)
    return GraspParams(**values)


class SimSkillExecutor:
    """Run the #53 simulated skills as a :class:`~.interfaces.SkillExecutor`.

    Parameters
    ----------
    backend
        The :class:`~so101_classical_control.sim.SimBackend` the skills drive. It
        must be the push-then-grasp scene the skills were written for.
    dt_s
        Trajectory digitisation step, seconds.
    capture_frames
        When ``True``, sample ``top_cam`` every ``frame_stride`` control steps
        during execution. The demo uses this to build its GIF; it is off by
        default so tests render nothing unless they ask for it.
    frame_stride
        Sampling stride, in control steps, when ``capture_frames`` is on.
    """

    def __init__(
        self,
        backend: SimBackend,
        *,
        dt_s: float = DEFAULT_EXECUTOR_DT_S,
        capture_frames: bool = False,
        frame_stride: int = 15,
    ) -> None:
        self._backend = backend
        self._dt_s = float(dt_s)
        self._capture_frames = capture_frames
        self._frame_stride = int(frame_stride)
        self._skills: dict[str, Any] = {
            "approach": ApproachSkill(),
            "push": PushSkill(),
            "grasp": GraspSkill(),
        }
        #: Ordered log of preview and execute calls, for tests to audit ordering.
        self.calls: list[dict[str, Any]] = []
        #: Images returned by :meth:`capture_images`, one mapping per attempt.
        self.captures: list[dict[str, np.ndarray]] = []
        #: ``top_cam`` frames sampled during each attempt's execution.
        self.frames_by_attempt: list[list[np.ndarray]] = [[]]
        self._attempt = 0

    @property
    def skill_names(self) -> tuple[str, ...]:
        """Skills this executor implements: ``approach``, ``push``, and ``grasp``."""
        return SIM_SKILL_NAMES

    @property
    def backend(self) -> SimBackend:
        """The backend this executor drives."""
        return self._backend

    def joint_targets_preview(
        self, skill: str, params: Mapping[str, Any]
    ) -> tuple[Mapping[str, float], ...]:
        """Return the skill's commanded segment endpoints without moving the arm.

        The preview reuses :meth:`Skill.plan`, which only reads backend state. It
        never commands joints, steps physics, or changes the book pose or
        ``backend.time_s``. Because the result depends on the current backend
        state, previewing a whole plan before execution reports the later steps
        as planned from that state, which is the initial state for a
        pre-execution gate; :meth:`execute` re-plans after earlier skills move the
        arm and book. See the module docstring ("Preview versus execute state").
        """
        self.calls.append({"kind": "preview", "skill": skill, "params": dict(params)})
        if skill not in self._skills:
            raise SkillExecutionError(f"skill {skill!r} is not implemented")
        built = _build_params(skill, params)
        plan = self._skills[skill].plan(self._backend, built)
        if not plan.ok:
            raise SkillExecutionError(plan.reason)
        return plan.waypoints()

    def execute(self, skill: str, params: Mapping[str, Any]) -> SkillOutcome:
        """Run ``skill`` on the backend and map its result to a :class:`SkillOutcome`."""
        self.calls.append({"kind": "execute", "skill": skill, "params": dict(params)})
        if skill not in self._skills:
            raise SkillExecutionError(f"skill {skill!r} is not implemented")
        built = _build_params(skill, params)
        attempt = self._attempt

        def on_step(step: int) -> None:
            if (
                self._capture_frames
                and self._frame_stride > 0
                and step % self._frame_stride == 0
            ):
                self.frames_by_attempt[attempt].append(
                    self._backend.get_camera_image("top_cam")
                )

        try:
            result = self._skills[skill].run(
                self._backend, built, dt_s=self._dt_s, on_step=on_step
            )
        except ValueError as error:
            # A range the adapter did not catch (e.g. a negative duration reaching
            # backend.step) becomes a recorded failed outcome, not a crash of the
            # loop. ``run_agent`` only catches SkillExecutionError.
            raise SkillExecutionError(str(error)) from error
        return SkillOutcome(
            skill=result.skill,
            success=bool(result.success),
            detail=result.reason,
            stage=skill,
        )

    def capture_images(self) -> dict[str, np.ndarray]:
        """Return RGB ``top_cam`` and ``wrist_cam`` images from the backend."""
        images = {
            "top_cam": self._backend.get_camera_image("top_cam"),
            "wrist_cam": self._backend.get_camera_image("wrist_cam"),
        }
        self.captures.append(images)
        self._attempt += 1
        self.frames_by_attempt.append([])
        return images

    @property
    def executed_skills(self) -> list[str]:
        """Skills that were executed, in order."""
        return [call["skill"] for call in self.calls if call["kind"] == "execute"]

    @property
    def previewed_skills(self) -> list[str]:
        """Skills whose preview the gate requested, in order."""
        return [call["skill"] for call in self.calls if call["kind"] == "preview"]
