"""Tests for the push-then-grasp skills on the push-then-grasp MuJoCo scene.

All tests are headless and deterministic. The scene XML and the vendored arm
assets are tracked files; no test depends on a gitignored artifact.
"""

from __future__ import annotations

import json

import pytest

from so101_classical_control.eval.preflight import (
    Status,
    check_run,
    joint_limits_from_mjcf,
)
from so101_classical_control.eval.run_log import load_record
from so101_classical_control.sim import SimBackend
from so101_classical_control.sim.push_grasp_scene import (
    BOARD_EDGE_X_M,
    BOARD_TOP_Z_M,
    BOOK_HALF_EXTENTS_M,
    push_grasp_scene_xml_path,
)
from so101_classical_control.skills import (
    ApproachParams,
    ApproachSkill,
    GraspParams,
    GraspSkill,
    PushSkill,
    run_push_then_grasp,
)
from so101_classical_control.skills.grasp import GRASP_LIFT_MIN_M
from so101_classical_control.skills.push import (
    BOOK_Z_TOL_M,
    MAX_EDGE_OVERHANG_M,
    MIN_EDGE_OVERHANG_M,
    PUSH_MIN_TRAVEL_M,
)

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def full_run(tmp_path_factory: pytest.TempPathFactory):
    """Run the composed sequence once and share it across read-only assertions."""
    out = tmp_path_factory.mktemp("push_grasp_run")
    with SimBackend(push_grasp_scene_xml_path()) as backend:
        result = run_push_then_grasp(backend, out_dir=out)
    return result, out


def test_skill_names() -> None:
    assert ApproachSkill().name == "approach"
    assert PushSkill().name == "push"
    assert GraspSkill().name == "grasp"


def test_grasp_is_clearly_labeled_standin() -> None:
    doc = GraspSkill.__doc__ or ""
    assert "stand-in" in doc.lower()
    assert "act" in doc.lower()


def test_starting_layout_grasp_aimed_at_the_book_does_not_lift_it() -> None:
    with SimBackend(push_grasp_scene_xml_path()) as backend:
        book = backend.get_body_pose("book")[:3, 3]

    leading_edge = float(book[0]) + BOOK_HALF_EXTENTS_M[0]
    assert leading_edge < BOARD_EDGE_X_M - 0.05, "book must start well away from the edge"
    assert book[2] == pytest.approx(BOARD_TOP_Z_M + BOOK_HALF_EXTENTS_M[2], abs=1e-9)
    assert BOOK_HALF_EXTENTS_M[2] < BOOK_HALF_EXTENTS_M[0]

    # Aim the grasp at the book's centroid where it lies on the board (jaws
    # straddling the width), not at the board edge. That attempt does not lift the
    # book, which is the measured motivation for pushing it to the edge first.
    with SimBackend(push_grasp_scene_xml_path()) as backend:
        in_place = GraspSkill().run(backend, GraspParams(in_place=True))
    assert in_place.success is False
    assert in_place.detail["lift_m"] < GRASP_LIFT_MIN_M


def test_push_moves_book_to_edge_and_keeps_it_on_the_board(full_run) -> None:
    result, _ = full_run
    push = next(skill for skill in result.skills if skill.skill == "push")
    assert push.success is True
    assert push.detail["travel_m"] >= PUSH_MIN_TRAVEL_M
    edge_distance = push.detail["final_edge_distance_m"]
    assert MIN_EDGE_OVERHANG_M <= edge_distance <= MAX_EDGE_OVERHANG_M
    resting_z = BOARD_TOP_Z_M + BOOK_HALF_EXTENTS_M[2]
    assert abs(push.detail["final_book_z_m"] - resting_z) <= BOOK_Z_TOL_M


def test_grasp_lifts_the_book_from_the_edge(full_run) -> None:
    result, _ = full_run
    grasp = next(skill for skill in result.skills if skill.skill == "grasp")
    assert grasp.success is True
    assert grasp.detail["lift_m"] >= GRASP_LIFT_MIN_M


def test_composed_sequence_writes_record_trajectory_and_frames(full_run) -> None:
    result, out = full_run
    assert result.success is True
    assert [skill.skill for skill in result.skills] == ["approach", "push", "grasp"]

    assert result.record_path is not None and result.record_path.is_file()
    record = load_record(result.record_path)
    assert record["runner"]["name"] == "classical_push_then_grasp"
    assert record["metrics"]["success"] is True
    assert record["metrics"]["extra"]["grasp_is_act_standin"] is True
    assert any("stand-in" in note for note in record["metrics"]["notes"])

    assert result.trajectory_path is not None and result.trajectory_path.is_file()
    trajectory = json.loads(result.trajectory_path.read_text(encoding="utf-8"))
    assert trajectory["unit"] == "rad"
    assert len(trajectory["commanded_targets"]) == result.logged_steps
    assert len(trajectory["measured_positions"]) == result.logged_steps
    assert len(trajectory["timestamps_s"]) == result.logged_steps

    for name in ("top_cam.png", "wrist_cam.png"):
        path = out / name
        assert path.is_file()
        assert path.read_bytes()[:8] == _PNG_MAGIC


def test_preflight_check_run_passes_on_produced_trajectory(full_run) -> None:
    result, _ = full_run
    record = load_record(result.record_path)
    trajectory = json.loads(result.trajectory_path.read_text(encoding="utf-8"))
    names = trajectory["joint_names"]

    def columns(rows: list[list[float]]) -> dict[str, list[float]]:
        return {name: [row[index] for row in rows] for index, name in enumerate(names)}

    positions = columns(trajectory["measured_positions"])
    targets = columns(trajectory["commanded_targets"])
    checks = check_run(
        record,
        positions_rad=positions,
        targets_rad=targets,
        dynamics_positions_rad=targets,
        timestamps_s=trajectory["timestamps_s"],
    )
    assert checks
    assert all(check.status in (Status.PASS, Status.SKIPPED) for check in checks)
    assert any(
        check.check_id == "dynamics.torque_within_limits" and check.status is Status.PASS
        for check in checks
    )
    assert any(
        check.check_id == "joint_limits.targets" and check.status is Status.PASS
        for check in checks
    )


def test_recorded_targets_stay_inside_the_joint_limits(full_run) -> None:
    result, _ = full_run
    limits = joint_limits_from_mjcf(push_grasp_scene_xml_path())
    for name, series in result.commanded_rad.items():
        low, high = limits[name]
        assert min(series) >= low - 1e-12
        assert max(series) <= high + 1e-12


def test_unreachable_target_reports_failure_not_success() -> None:
    with SimBackend(push_grasp_scene_xml_path()) as backend:
        result = ApproachSkill().run(
            backend, ApproachParams(target_pinch_m=(2.0, 0.0, 0.03))
        )
    assert result.success is False
    assert result.trajectory is None
    assert "unreachable" in result.reason.lower()


def test_sequence_is_deterministic(full_run) -> None:
    first, _ = full_run
    with SimBackend(push_grasp_scene_xml_path()) as backend:
        second = run_push_then_grasp(backend)
    assert second.success is True
    assert second.logged_steps == first.logged_steps
    for key in ("final_book_x_m", "final_book_y_m", "final_book_z_m"):
        assert second.detail[key] == pytest.approx(first.detail[key], abs=1e-9)
    for name, series in second.commanded_rad.items():
        assert series == first.commanded_rad[name]
