"""Compose the approach, push, and grasp skills into one auditable run.

:func:`run_push_then_grasp` drives a :class:`~so101_classical_control.sim.SimBackend`
through ``approach -> push -> grasp``, measures success from simulation state, and
optionally writes a ``run-record/1`` JSON, a preflight trajectory JSON (``unit``
``rad``), and ``top_cam`` / ``wrist_cam`` PNG frames.

The grasp is a classical simulation stand-in for the ACT policy used on the
physical arm; see :mod:`so101_classical_control.skills.grasp`. No hardware and no
network are involved.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..backend import JOINT_NAMES
from ..eval.conditions import DEFAULT_CONDITIONS_PATH
from ..eval.run_log import Unavailable, build_record, write_record
from ..sim import SimBackend
from ..sim.push_grasp_scene import push_grasp_scene_xml_path
from .approach import ApproachSkill
from .base import DEFAULT_DT_S, SkillResult
from .grasp import GRASP_LIFT_MIN_M, GraspSkill
from .push import PushSkill

__all__ = ["PushThenGraspResult", "run_push_then_grasp", "write_trajectory_json"]

_GRASP_STANDIN_NOTE = (
    "grasp is a classical simulation stand-in for the ACT policy used on the physical arm"
)


@dataclass(frozen=True)
class PushThenGraspResult:
    """Outcome and recorded traces of a composed push-then-grasp run."""

    success: bool
    skills: tuple[SkillResult, ...]
    completion_time_s: float
    logged_steps: int
    commanded_rad: dict[str, list[float]]
    measured_rad: dict[str, list[float]]
    timestamps_s: tuple[float, ...]
    record: dict[str, Any] | None = None
    record_path: Path | None = None
    trajectory_path: Path | None = None
    frame_paths: tuple[Path, ...] = ()
    detail: dict[str, float] = field(default_factory=dict)


def write_trajectory_json(
    path: str | Path,
    commanded_rad: dict[str, list[float]],
    measured_rad: dict[str, list[float]],
    timestamps_s: list[float] | tuple[float, ...],
) -> Path:
    """Write a preflight ``check-run`` trajectory file in ``rad`` units."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    n_steps = len(timestamps_s)
    commanded_rows = [
        [float(commanded_rad[name][step]) for name in JOINT_NAMES] for step in range(n_steps)
    ]
    measured_rows = [
        [float(measured_rad[name][step]) for name in JOINT_NAMES] for step in range(n_steps)
    ]
    payload = {
        "unit": "rad",
        "joint_names": list(JOINT_NAMES),
        "timestamps_s": [float(value) for value in timestamps_s],
        "commanded_targets": commanded_rows,
        "measured_positions": measured_rows,
    }
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _save_rgb(path: Path, image: np.ndarray) -> Path:
    from PIL import Image

    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB image, got {array.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path)
    return path


def run_push_then_grasp(
    backend: SimBackend,
    *,
    dt_s: float = DEFAULT_DT_S,
    environment: str = "mujoco_mps",
    out_dir: str | Path | None = None,
    frame_stride: int | None = None,
    frame_sink: Callable[[np.ndarray], None] | None = None,
) -> PushThenGraspResult:
    """Run ``approach -> push -> grasp`` and measure success from simulation state.

    When ``out_dir`` is given, write ``<run_id>.json`` (``run-record/1``),
    ``trajectory.json`` (preflight format, ``unit`` ``rad``), and
    ``top_cam.png`` / ``wrist_cam.png`` of the final state. When ``frame_sink``
    and ``frame_stride`` are given, ``frame_sink`` receives the ``top_cam`` RGB
    image every ``frame_stride`` steps during execution.
    """
    start_time = float(backend.time_s)
    skills: tuple[type, ...] = (ApproachSkill, PushSkill, GraspSkill)

    commanded: dict[str, list[float]] = {name: [] for name in JOINT_NAMES}
    measured: dict[str, list[float]] = {name: [] for name in JOINT_NAMES}
    timestamps: list[float] = []

    def on_step(step: int) -> None:
        if frame_sink is not None and frame_stride and step % frame_stride == 0:
            frame_sink(backend.get_camera_image("top_cam"))

    results: list[SkillResult] = []
    for index, skill_type in enumerate(skills):
        result = skill_type().run(backend, None, dt_s=dt_s, on_step=on_step)
        results.append(result)
        if result.commanded_rad is not None:
            # Each skill's trajectory starts by re-recording the current pose at its
            # start time, which repeats the previous skill's last sample. Skip that
            # duplicate row so the combined timestamps stay strictly increasing.
            first = 0 if index == 0 else 1
            for name in JOINT_NAMES:
                commanded[name].extend(result.commanded_rad[name][first:])
                measured[name].extend(result.measured_rad[name][first:])
            timestamps.extend(result.timestamps_s[first:])
        if not result.success:
            break

    completion_time_s = float(backend.time_s) - start_time
    success = len(results) == len(skills) and all(item.success for item in results)

    push_detail = next((r.detail for r in results if r.skill == "push"), {})
    grasp_detail = next((r.detail for r in results if r.skill == "grasp"), {})
    final_book = backend.get_body_pose("book")[:3, 3]

    record: dict[str, Any] | None = None
    record_path: Path | None = None
    trajectory_path: Path | None = None
    frame_paths: list[Path] = []

    if out_dir is not None:
        folder = Path(out_dir)
        extra: dict[str, Any] = {
            "final_book_position_m": [float(value) for value in final_book],
            "grasp_lift_min_m": float(GRASP_LIFT_MIN_M),
            "grasp_is_act_standin": True,
        }
        if "final_edge_distance_m" in push_detail:
            extra["final_edge_distance_m"] = float(push_detail["final_edge_distance_m"])
        if "travel_m" in push_detail:
            extra["push_travel_m"] = float(push_detail["travel_m"])
        if "lift_m" in grasp_detail:
            extra["book_lift_m"] = float(grasp_detail["lift_m"])
        record = build_record(
            environment=environment,
            runner_kind="classical",
            runner_name="classical_push_then_grasp",
            control_hz=1.0 / dt_s,
            artifacts={
                "policy": Unavailable("classical control does not use a learned policy"),
                "condition": DEFAULT_CONDITIONS_PATH,
                "mjcf": push_grasp_scene_xml_path(),
                "calibration": Unavailable("simulation ground-truth poses used directly"),
            },
            metrics={
                "success": success,
                "completion_time_s": completion_time_s,
                "final_sponge_position_m": None,
                "final_paper_position_m": None,
                "logged_steps": len(timestamps),
                "video_frames": None,
                "notes": [_GRASP_STANDIN_NOTE],
                "extra": extra,
            },
        )
        record_path = write_record(record, folder)
        if len(timestamps) > 0:
            trajectory_path = write_trajectory_json(
                folder / "trajectory.json", commanded, measured, timestamps
            )
        frame_paths.append(_save_rgb(folder / "top_cam.png", backend.get_camera_image("top_cam")))
        frame_paths.append(
            _save_rgb(folder / "wrist_cam.png", backend.get_camera_image("wrist_cam"))
        )

    return PushThenGraspResult(
        success=success,
        skills=tuple(results),
        completion_time_s=completion_time_s,
        logged_steps=len(timestamps),
        commanded_rad=commanded,
        measured_rad=measured,
        timestamps_s=tuple(timestamps),
        record=record,
        record_path=record_path,
        trajectory_path=trajectory_path,
        frame_paths=tuple(frame_paths),
        detail={
            "final_book_x_m": float(final_book[0]),
            "final_book_y_m": float(final_book[1]),
            "final_book_z_m": float(final_book[2]),
            **{f"push_{key}": value for key, value in push_detail.items()},
            **{f"grasp_{key}": value for key, value in grasp_detail.items()},
        },
    )
