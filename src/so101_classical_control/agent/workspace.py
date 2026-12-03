"""Documented workspace bounds used by the safety gate (Issue #54).

A plan may only command the tool to points inside a coarse box: within the
arm's reachable radius and above the desk. Two facts define the box, and both
are model facts of this repository, not tuned thresholds:

* **Reach radius** — the upper bound on the distance from the robot base to
  ``gripperframe`` that :func:`so101_classical_control.goals._workspace_radius_bound`
  derives by summing the DH link lengths (re-exported as
  ``SO101_WORKSPACE_RADIUS_BOUND``). No configuration can exceed it.
* **Z floor** — the desk top surface, which the sponge-to-paper scene places at
  ``z = 0`` in the ``baseframe`` frame. A tool target below the desk is outside
  the workspace.

The gate applies :data:`~so101_classical_control.eval.preflight.SOFT_LIMIT_INSET_RAD`
to the joints, so a waypoint that only touches a limit is rejected, matching the
MuJoCo preflight rule for commanded targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from ..goals import SO101_WORKSPACE_RADIUS_BOUND


@dataclass(frozen=True)
class WorkspaceBounds:
    """A coarse Cartesian box for the tool tip, in the robot base frame.

    Attributes
    ----------
    reach_radius_m
        Largest allowed horizontal distance from the base to the tool tip.
    z_floor_m
        Lowest allowed tool-tip height; the desk top surface.
    """

    reach_radius_m: float = SO101_WORKSPACE_RADIUS_BOUND
    z_floor_m: float = 0.0

    def violation(self, x: float, y: float, z: float) -> str | None:
        """Return a human-readable violation for a point, or ``None`` if inside."""
        radius = (x * x + y * y) ** 0.5
        if radius > self.reach_radius_m:
            return (
                f"reach radius {radius:.4f} m exceeds the "
                f"{self.reach_radius_m:.4f} m bound"
            )
        if z < self.z_floor_m:
            return f"z={z:.4f} m is below the desk floor {self.z_floor_m:.4f} m"
        return None


#: Default box: the model's reachable radius and the desk top surface.
DEFAULT_WORKSPACE: Final[WorkspaceBounds] = WorkspaceBounds()
