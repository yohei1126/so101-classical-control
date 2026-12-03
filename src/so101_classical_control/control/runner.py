"""Classical control execution and run-record logging for SO-101 pick-and-place."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from ..backend import JOINT_NAMES, RobotBackend
from ..eval.conditions import DEFAULT_CONDITIONS_PATH
from ..eval.preflight import joint_limits_from_mjcf
from ..eval.run_log import Unavailable, build_record, write_record
from ..perception import observe_task_targets
from ..planning import JointTrajectory, plan_pick_and_place_trajectory
from ..sim.scene import scene_xml_path

__all__ = ["PickAndPlaceResult", "execute_trajectory", "run_pick_and_place"]

_PAPER_HALF_EXTENTS_M: Final[tuple[float, float]] = (0.15, 0.1025)
_REST_HEIGHT_M: Final[float] = 0.05


@dataclass(frozen=True)
class PickAndPlaceResult:
    """Outcome and recorded traces from executing a pick-and-place trajectory."""

    success: bool
    completion_time_s: float
    sponge_final_pose: np.ndarray
    paper_pose: np.ndarray
    logged_steps: int
    timestamps_s: tuple[float, ...]
    commanded_rad: dict[str, list[float]]
    measured_rad: dict[str, list[float]]
    phases: tuple[str, ...]
    record: dict[str, Any] | None = None
    record_path: Path | None = None


def _is_sponge_on_paper(sponge_pose: np.ndarray, paper_pose: np.ndarray) -> bool:
    """Return ``True`` when the sponge centre rests within the paper footprint."""
    dx = abs(float(sponge_pose[0, 3]) - float(paper_pose[0, 3]))
    dy = abs(float(sponge_pose[1, 3]) - float(paper_pose[1, 3]))
    z = float(sponge_pose[2, 3])
    return (
        dx <= _PAPER_HALF_EXTENTS_M[0]
        and dy <= _PAPER_HALF_EXTENTS_M[1]
        and 0.0 <= z <= _REST_HEIGHT_M
    )


def execute_trajectory(
    backend: RobotBackend,
    trajectory: JointTrajectory,
    *,
    on_step: Callable[[int], None] | None = None,
) -> tuple[dict[str, list[float]], dict[str, list[float]], list[float]]:
    """Drive ``backend`` along ``trajectory`` and return commanded, measured, and timestamps.

    ``on_step``, when given, is called with the step index after each step has
    been applied and recorded. A caller can use it to sample the backend (for
    example to capture camera frames on a stride).
    """
    commanded: dict[str, list[float]] = {name: [] for name in JOINT_NAMES}
    measured: dict[str, list[float]] = {name: [] for name in JOINT_NAMES}
    timestamps: list[float] = []

    for step in range(trajectory.n_steps):
        if step > 0:
            dt = float(trajectory.timestamps_s[step] - trajectory.timestamps_s[step - 1])
            backend.command_joint_targets(trajectory.step_targets(step))
            backend.step(dt)
        pos = backend.read_joint_positions()
        targets = trajectory.step_targets(step)
        for name in JOINT_NAMES:
            commanded[name].append(targets[name])
            measured[name].append(float(pos[name]))
        timestamps.append(float(backend.time_s))
        if on_step is not None:
            on_step(step)

    return commanded, measured, timestamps


def run_pick_and_place(
    backend: RobotBackend,
    *,
    dt_s: float = 0.02,
    settle_s: float = 0.5,
    environment: str = "mujoco_mps",
    out_dir: Path | None = None,
) -> PickAndPlaceResult:
    """Observe targets, plan cubic pick-and-place trajectory, execute, and optionally log."""
    mjcf_path = scene_xml_path()
    limits = joint_limits_from_mjcf(mjcf_path)
    initial_targets = observe_task_targets(backend)  # type: ignore[arg-type]
    start_time = float(backend.time_s)

    trajectory = plan_pick_and_place_trajectory(
        initial_targets.sponge_pose,
        initial_targets.paper_pose,
        backend.read_joint_positions(),
        limits,
        dt_s=dt_s,
    )
    commanded, measured, timestamps = execute_trajectory(backend, trajectory)
    backend.step(settle_s)

    final_targets = observe_task_targets(backend)  # type: ignore[arg-type]
    completion_time_s = float(backend.time_s) - start_time
    success = _is_sponge_on_paper(final_targets.sponge_pose, final_targets.paper_pose)

    record = build_record(
        environment=environment,
        runner_kind="classical",
        runner_name="classical_pick_and_place",
        control_hz=1.0 / dt_s,
        artifacts={
            "policy": Unavailable("classical control does not use a learned policy"),
            "condition": DEFAULT_CONDITIONS_PATH,
            "mjcf": mjcf_path,
            "calibration": Unavailable("simulation ground-truth poses used directly"),
        },
        metrics={
            "success": success,
            "completion_time_s": completion_time_s,
            "final_sponge_position_m": [float(v) for v in final_targets.sponge_pose[:3, 3]],
            "final_paper_position_m": [float(v) for v in final_targets.paper_pose[:3, 3]],
            "logged_steps": len(timestamps),
            "video_frames": None,
            "notes": None,
        },
    )
    written_path: Path | None = None
    if out_dir is not None:
        written_path = write_record(record, out_dir)

    return PickAndPlaceResult(
        success=success,
        completion_time_s=completion_time_s,
        sponge_final_pose=final_targets.sponge_pose,
        paper_pose=final_targets.paper_pose,
        logged_steps=len(timestamps),
        timestamps_s=tuple(timestamps),
        commanded_rad=commanded,
        measured_rad=measured,
        phases=trajectory.phases,
        record=record,
        record_path=written_path,
    )
