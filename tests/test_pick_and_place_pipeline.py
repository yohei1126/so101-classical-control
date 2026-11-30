"""Tests for the classical perception, planning, and control pick-and-place pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from preflight_helpers import SCENE
from so101_classical_control.backend import JOINT_NAMES
from so101_classical_control.control import execute_trajectory, run_pick_and_place
from so101_classical_control.control.runner import _is_sponge_on_paper
from so101_classical_control.eval.preflight import (
    SOFT_LIMIT_INSET_RAD,
    Status,
    check_run,
    check_torque_within_limits,
    joint_limits_from_mjcf,
)
from so101_classical_control.perception import observe_task_targets
from so101_classical_control.planning import plan_pick_and_place_trajectory
from so101_classical_control.sim import SimBackend


def test_observe_and_plan_respects_soft_limits_and_torque_limits() -> None:
    limits = joint_limits_from_mjcf(SCENE)
    with SimBackend() as backend:
        targets = observe_task_targets(backend)
        assert targets.sponge_pose.shape == (4, 4)
        assert targets.paper_pose.shape == (4, 4)
        trajectory = plan_pick_and_place_trajectory(
            targets.sponge_pose,
            targets.paper_pose,
            backend.read_joint_positions(),
            limits,
            dt_s=0.02,
        )

    assert trajectory.n_steps > 100
    for name in JOINT_NAMES:
        low, high = limits[name]
        series = trajectory.positions_rad[name]
        assert float(series.min()) >= low + SOFT_LIMIT_INSET_RAD - 1e-12
        assert float(series.max()) <= high - SOFT_LIMIT_INSET_RAD + 1e-12

    torque_check = check_torque_within_limits(
        SCENE, trajectory.positions_rad, timestamps_s=trajectory.timestamps_s
    )
    assert torque_check.status is Status.PASS


def test_run_pick_and_place_succeeds_and_passes_preflight(tmp_path: Path) -> None:
    with SimBackend() as backend:
        result = run_pick_and_place(backend, dt_s=0.02, out_dir=tmp_path)

    assert result.success is True
    assert result.logged_steps == len(result.timestamps_s)
    assert result.record_path is not None
    assert result.record_path.is_file()

    record = json.loads(result.record_path.read_text(encoding="utf-8"))
    assert record["metrics"]["success"] is True

    checks = check_run(
        record,
        positions_rad=result.measured_rad,
        targets_rad=result.commanded_rad,
        dynamics_positions_rad=result.commanded_rad,
        timestamps_s=list(result.timestamps_s),
    )
    assert checks
    assert all(c.status in (Status.PASS, Status.SKIPPED) for c in checks)
    assert any(
        c.check_id == "dynamics.torque_within_limits" and c.status is Status.PASS for c in checks
    )
    assert any(c.check_id == "joint_limits.targets" and c.status is Status.PASS for c in checks)


@pytest.mark.parametrize("jaw_y_offset_m", (0.030, 0.035, 0.040, 0.045))
def test_pick_and_place_succeeds_across_jaw_straddle_band(jaw_y_offset_m: float) -> None:
    """Extended-reach grasp succeeds deterministically across the documented Y-straddle band."""
    limits = joint_limits_from_mjcf(SCENE)
    with SimBackend() as backend:
        initial = observe_task_targets(backend)
        trajectory = plan_pick_and_place_trajectory(
            initial.sponge_pose,
            initial.paper_pose,
            backend.read_joint_positions(),
            limits,
            dt_s=0.02,
            jaw_y_offset_m=jaw_y_offset_m,
        )
        execute_trajectory(backend, trajectory)
        backend.step(0.5)
        final = observe_task_targets(backend)
        assert _is_sponge_on_paper(final.sponge_pose, final.paper_pose) is True
