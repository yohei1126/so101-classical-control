"""Documented workspace floor used by the safety gate (Issue #54).

A plan may only command the tool to points at or above the desk. This module
defines that one model fact:

* **Z floor** — the desk top surface, which the sponge-to-paper scene places at
  ``z = 0`` in the ``baseframe`` frame. A tool target below the desk is outside
  the workspace.

Only the desk floor is checked here. A separate horizontal "reach radius" check
was removed because it is redundant: ``SO101_WORKSPACE_RADIUS_BOUND`` bounds the
full 3D distance from the base to ``gripperframe`` by summing the DH link
lengths, and each link translation of the kinematic chain contributes at most
its own norm. So for *any* joint configuration the forward-kinematics tool point
already satisfies ``sqrt(x^2 + y^2 + z^2) <= SO101_WORKSPACE_RADIUS_BOUND``, and
therefore its horizontal distance ``sqrt(x^2 + y^2)`` does too. Comparing the
horizontal distance against that same 3D bound could never reject a waypoint, so
the check is not a real constraint and is not claimed as one.

The gate applies :data:`~so101_classical_control.eval.preflight.SOFT_LIMIT_INSET_RAD`
to the joints, so a waypoint that only touches a limit is rejected, matching the
MuJoCo preflight rule for commanded targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class WorkspaceBounds:
    """The desk floor for the tool tip, in the robot base frame.

    Attributes
    ----------
    z_floor_m
        Lowest allowed tool-tip height; the desk top surface.
    """

    z_floor_m: float = 0.0

    def violation(self, x: float, y: float, z: float) -> str | None:
        """Return a human-readable violation for a point, or ``None`` if inside.

        ``x`` and ``y`` are accepted for the gate's positional call and future
        bounds, but only the desk floor (``z``) is constrained here.
        """
        if z < self.z_floor_m:
            return f"z={z:.4f} m is below the desk floor {self.z_floor_m:.4f} m"
        return None


#: Default bounds: the desk top surface.
DEFAULT_WORKSPACE: Final[WorkspaceBounds] = WorkspaceBounds()
