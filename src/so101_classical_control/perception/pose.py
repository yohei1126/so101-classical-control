"""Object pose observation interfaces for tabletop pick-and-place."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

__all__ = ["PoseProvider", "TaskTargets", "observe_task_targets"]


class PoseProvider(Protocol):
    """Backend or perception source that provides named body poses in the base frame."""

    def get_body_pose(self, body: str) -> np.ndarray:
        """Return the ``(4, 4)`` pose of ``body`` in the robot base frame."""


@dataclass(frozen=True)
class TaskTargets:
    """Observed poses of the sponge and paper in the robot base frame."""

    sponge_pose: np.ndarray
    paper_pose: np.ndarray


def observe_task_targets(source: PoseProvider) -> TaskTargets:
    """Return the sponge and paper ``(4, 4)`` poses from ``source``."""
    return TaskTargets(
        sponge_pose=np.asarray(source.get_body_pose("sponge"), dtype=np.float64),
        paper_pose=np.asarray(source.get_body_pose("paper"), dtype=np.float64),
    )
