"""A deterministic :class:`~.interfaces.SkillExecutor` for tests and the demo.

:class:`FakeSkillExecutor` implements every named skill with a small, fixed
joint-space preview and a scripted success/failure outcome. It records every
call, so a test can assert that a gate-rejected plan issued **no** execution
(no ``execute`` call, and therefore no ``command_joint_targets`` anywhere).

The previews are in-limit by construction for the shared scene, except where a
test injects its own waypoints. The ``far_reach`` and ``below_desk`` waypoints
are deliberate violations used to prove the gate rejects them: they are previews
only, never executed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from ..kinematics import ARM_JOINT_NAMES
from .interfaces import SKILL_NAMES, SkillOutcome

#: In-limit arm configurations used as previews. Each is inside the MJCF
#: ``jnt_range`` with room to spare and its ``gripperframe`` is above the desk.
_SAFE_WAYPOINTS: Final[dict[str, tuple[tuple[float, ...], ...]]] = {
    "approach": ((0.0, 0.30, -0.30, 1.10, 0.0), (0.10, 0.30, -0.30, 1.10, 0.0)),
    "push": ((0.10, 0.30, -0.30, 1.10, 0.0), (0.20, 0.35, -0.35, 1.15, 0.0)),
    "grasp": ((0.20, 0.35, -0.35, 1.15, 0.0),),
    "place": ((0.20, 0.35, -0.35, 1.15, 0.0), (0.30, 0.30, -0.45, 1.20, 0.0)),
}

#: A preview that violates a joint limit: ``shoulder_pan`` far past its range.
#: Used by tests and the demo as an ``override`` so the gate rejects the step.
JOINT_LIMIT_VIOLATION_WAYPOINT: Final[dict[str, float]] = {
    "shoulder_pan": 3.5,
    "shoulder_lift": 0.30,
    "elbow_flex": -0.30,
    "wrist_flex": 1.10,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}

#: A preview whose tool pose is under the desk: within joint limits, but its
#: ``gripperframe`` z is below the workspace floor. Used to prove the gate
#: rejects a workspace violation.
WORKSPACE_VIOLATION_WAYPOINT: Final[dict[str, float]] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 1.70,
    "elbow_flex": 0.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}


def _to_mapping(angles: Sequence[float]) -> dict[str, float]:
    """Return a joint mapping from five arm angles plus a closed gripper."""
    mapping = {
        name: float(value) for name, value in zip(ARM_JOINT_NAMES, angles, strict=True)
    }
    mapping["gripper"] = 0.0
    return mapping


@dataclass
class FakeSkillExecutor:
    """Scripted skill executor that records every call.

    Parameters
    ----------
    outcomes
        Per-skill scripted results, consumed in order per skill. A skill with no
        scripted outcome defaults to success. The key ``"*"`` is a fallback
        script applied to any skill.
    skill_names
        The skills this executor claims to implement (defaults to the four task
        primitives).
    previews
        Optional per-skill waypoint overrides, each a sequence of joint
        mappings. Used by tests to force a gate violation.
    images
        Optional camera images returned by :meth:`capture_images`; defaults to
        small deterministic synthetic frames.
    """

    outcomes: Mapping[str, Sequence[bool | SkillOutcome]] = field(default_factory=dict)
    skill_names: tuple[str, ...] = SKILL_NAMES
    previews: Mapping[str, Sequence[Mapping[str, float]]] = field(default_factory=dict)
    images: Mapping[str, np.ndarray] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    _cursors: dict[str, int] = field(default_factory=dict, repr=False)

    def joint_targets_preview(
        self, skill: str, params: Mapping[str, Any]
    ) -> tuple[Mapping[str, float], ...]:
        """Return the waypoints ``skill`` would command; records nothing issued."""
        self.calls.append({"kind": "preview", "skill": skill, "params": dict(params)})
        if skill in self.previews:
            return tuple(dict(waypoint) for waypoint in self.previews[skill])
        angles = _SAFE_WAYPOINTS.get(skill)
        if angles is None:
            raise KeyError(f"no preview for skill {skill!r}")
        return tuple(_to_mapping(a) for a in angles)

    def execute(self, skill: str, params: Mapping[str, Any]) -> SkillOutcome:
        """Record the execution and return the next scripted outcome."""
        self.calls.append({"kind": "execute", "skill": skill, "params": dict(params)})
        script = self.outcomes.get(skill)
        if script is None:
            script = self.outcomes.get("*", ())
        cursor = self._cursors.get(skill, 0)
        self._cursors[skill] = cursor + 1
        if cursor < len(script):
            item = script[cursor]
            if isinstance(item, SkillOutcome):
                return item
            return SkillOutcome(skill=skill, success=bool(item), detail="scripted")
        return SkillOutcome(skill=skill, success=True, detail="default")

    def capture_images(self) -> dict[str, np.ndarray]:
        """Return the configured images or small deterministic synthetic frames."""
        if self.images is not None:
            return dict(self.images)
        return {
            "top_cam": _synthetic_frame((16, 16), (40, 120, 200)),
            "wrist_cam": _synthetic_frame((16, 16), (200, 120, 40)),
        }

    @property
    def executed(self) -> list[str]:
        """Skills that were actually executed, in order."""
        return [call["skill"] for call in self.calls if call["kind"] == "execute"]

    @property
    def previewed(self) -> list[str]:
        """Skills whose preview the gate requested, in order."""
        return [call["skill"] for call in self.calls if call["kind"] == "preview"]

    def reset_log(self) -> None:
        """Clear the call log and outcome cursors."""
        self.calls.clear()
        self._cursors.clear()


def _synthetic_frame(shape: tuple[int, int], color: tuple[int, int, int]) -> np.ndarray:
    """Return a solid RGB ``uint8`` frame of the given shape."""
    frame = np.zeros((*shape, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame
