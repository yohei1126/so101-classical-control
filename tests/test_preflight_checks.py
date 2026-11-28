"""Each preflight check, tied to the recorded incident it exists for."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from preflight_helpers import SCENE, make_record
from so101_classical_control.eval.conditions import load_conditions
from so101_classical_control.eval.preflight import (
    SOFT_LIMIT_INSET_RAD,
    Status,
    check_calibration_not_stale,
    check_commanded_targets,
    check_joint_positions_in_range,
    check_mjcf_loads,
    check_run,
    check_runs_comparable,
    check_video_matches_steps,
    joint_limits_from_mjcf,
    overall_status,
)
from so101_classical_control.eval.run_log import Unavailable
from so101_classical_control.sim import l03_demo

LIMITS = joint_limits_from_mjcf(SCENE)
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HASH_A = "a" * 64
HASH_B = "b" * 64


def test_limits_come_from_the_vendored_model() -> None:
    assert set(ARM) <= set(LIMITS)
    assert LIMITS["wrist_flex"] == pytest.approx((-1.658063, 1.658063))
    assert "sponge_free" not in LIMITS  # unlimited free joint


# --- joint_limits.range: PR #32 and PR #31 -------------------------------------------------


@given(data=st.data())
def test_any_position_inside_the_range_passes(data) -> None:
    joint = data.draw(st.sampled_from(ARM))
    low, high = LIMITS[joint]
    values = data.draw(st.lists(st.floats(low, high), min_size=1, max_size=5))
    assert check_joint_positions_in_range(LIMITS, {joint: values}).status is Status.PASS


@given(data=st.data())
def test_any_position_outside_the_range_fails_with_no_tolerance(data) -> None:
    joint = data.draw(st.sampled_from(ARM))
    low, high = LIMITS[joint]
    outside = data.draw(
        st.sampled_from([math.nextafter(high, math.inf), math.nextafter(low, -math.inf)])
    )
    result = check_joint_positions_in_range(LIMITS, {joint: [0.0, outside]})
    assert result.status is Status.FAIL


def test_range_endpoints_are_inclusive() -> None:
    for joint in ARM:
        low, high = LIMITS[joint]
        assert check_joint_positions_in_range(LIMITS, {joint: [low, high]}).status is Status.PASS


def test_pr32_overshoot_of_2_6e_minus_4_rad_is_caught() -> None:
    low, high = LIMITS["wrist_flex"]
    result = check_joint_positions_in_range(LIMITS, {"wrist_flex": [high + 2.60e-4]})
    assert result.status is Status.FAIL
    assert "PR #32" in result.source


def test_pr31_wrist_flex_1_673_rad_is_caught() -> None:
    result = check_joint_positions_in_range(LIMITS, {"wrist_flex": [1.673]})
    assert result.status is Status.FAIL


def test_values_in_degrees_fall_outside_the_radian_limits() -> None:
    # Not a separate rule: a 95-degree wrist_flex written as 95.0 is outside +-1.658 rad.
    assert check_joint_positions_in_range(LIMITS, {"wrist_flex": [95.0]}).status is Status.FAIL


def test_nan_and_unknown_joint_fail() -> None:
    assert check_joint_positions_in_range(LIMITS, {"wrist_flex": [math.nan]}).failed
    assert check_joint_positions_in_range(LIMITS, {"elbow": [0.0]}).failed


# --- joint_limits.targets: PR #32 and PR #31 -----------------------------------------------


def test_inset_constant_is_the_one_pr32_introduced() -> None:
    assert SOFT_LIMIT_INSET_RAD == l03_demo.FK_SWEEP_ENDPOINT_INSET == 1e-3


def test_mujoco_target_at_the_exact_endpoint_fails_but_the_inset_endpoint_passes() -> None:
    low, high = LIMITS["wrist_roll"]
    for env in ("mujoco_mps", "mujoco_gpu"):
        assert check_commanded_targets(LIMITS, {"wrist_roll": [high]}, env).failed
        assert check_commanded_targets(LIMITS, {"wrist_roll": [low]}, env).failed
        inset = {"wrist_roll": [low + SOFT_LIMIT_INSET_RAD, high - SOFT_LIMIT_INSET_RAD]}
        assert check_commanded_targets(LIMITS, inset, env).status is Status.PASS


def test_real_robot_target_may_sit_at_the_endpoint_but_not_past_it() -> None:
    low, high = LIMITS["wrist_flex"]
    assert check_commanded_targets(LIMITS, {"wrist_flex": [low, high]}, "so101_real").status is (
        Status.PASS
    )
    assert check_commanded_targets(LIMITS, {"wrist_flex": [1.673]}, "so101_real").failed


# --- mjcf.loads: Issue #33 -----------------------------------------------------------------


def test_the_scene_loads_from_any_working_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert check_mjcf_loads(SCENE).status is Status.PASS


def test_a_scene_with_an_unresolved_mesh_file_fails(tmp_path: Path) -> None:
    # The Issue #33 shape: a bare file= reference that does not resolve.
    broken = tmp_path / "broken.xml"
    broken.write_text(
        '<mujoco><asset><mesh name="m" file="tablelegs.obj"/></asset>'
        '<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>',
        encoding="utf-8",
    )
    result = check_mjcf_loads(broken)
    assert result.status is Status.FAIL
    assert "tablelegs.obj" in result.message


def test_a_missing_file_fails(tmp_path: Path) -> None:
    assert check_mjcf_loads(tmp_path / "none.xml").failed


# --- calibration.not_stale: PRs #28 and #29 ------------------------------------------------


def test_calibration_bound_to_the_same_mjcf_passes(tmp_path: Path) -> None:
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    probe = make_record(tmp_path)
    same = probe["artifacts"]["mjcf"]["sha256"]
    record = make_record(tmp_path, calibration=calibration, bound=same, run_id="same")
    assert check_calibration_not_stale(record).status is Status.PASS
    stale = make_record(tmp_path, calibration=calibration, bound=HASH_A, run_id="stale")
    result = check_calibration_not_stale(stale)
    assert result.status is Status.FAIL
    assert "PR #28" in result.source


def test_calibration_without_a_recorded_binding_is_pending(tmp_path: Path) -> None:
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    record = make_record(tmp_path, calibration=calibration)
    assert check_calibration_not_stale(record).status is Status.PENDING


def test_no_calibration_or_real_robot_is_skipped(tmp_path: Path) -> None:
    assert check_calibration_not_stale(make_record(tmp_path)).status is Status.SKIPPED
    real = make_record(tmp_path, environment="so101_real", run_id="real")
    assert check_calibration_not_stale(real).status is Status.SKIPPED


# --- video.frames_match_steps: PR #32 ------------------------------------------------------


@given(steps=st.integers(0, 10_000), frames=st.integers(0, 10_000))
def test_frames_must_equal_logged_steps(steps: int, frames: int) -> None:
    record = {"metrics": {"logged_steps": steps, "video_frames": frames}}
    expected = Status.PASS if steps == frames else Status.FAIL
    assert check_video_matches_steps(record).status is expected


def test_no_video_is_skipped() -> None:
    record = {"metrics": {"logged_steps": 5, "video_frames": None}}
    assert check_video_matches_steps(record).status is Status.SKIPPED


# --- check_run -----------------------------------------------------------------------------


def test_check_run_runs_every_check_the_inputs_allow(tmp_path: Path) -> None:
    record = make_record(tmp_path, metrics={"logged_steps": 3, "video_frames": 3})
    results = check_run(
        record,
        positions_rad={"wrist_flex": [0.0, 1.7]},
        targets_rad={"wrist_flex": [0.0]},
    )
    ids = {r.check_id: r.status for r in results}
    assert ids["mjcf.loads"] is Status.PASS
    assert ids["joint_limits.range"] is Status.FAIL
    assert ids["joint_limits.targets"] is Status.PASS
    assert overall_status(results) is Status.FAIL


def test_check_run_without_an_mjcf_runs_only_record_checks(tmp_path: Path) -> None:
    record = make_record(tmp_path, environment="so101_real", mjcf=Unavailable("not used"))
    assert {r.check_id for r in check_run(record)} == {
        "video.frames_match_steps",
        "calibration.not_stale",
    }


def test_every_check_cites_a_recorded_incident(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    other = make_record(tmp_path, run_id="other")
    results = check_run(
        record, positions_rad={"wrist_flex": [0.0]}, targets_rad={"wrist_flex": [0.0]}
    )
    results += check_runs_comparable(record, other, load_conditions())
    for result in results:
        assert "PR #" in result.source or "Issue #" in result.source, result.check_id


# --- comparable.*: Issues #24, #35, PRs #28/#29 --------------------------------------------


def test_identical_conditions_are_comparable_except_pending_values(tmp_path: Path) -> None:
    a = make_record(tmp_path, environment="so101_real", runner_kind="act", run_id="a")
    b = make_record(tmp_path, environment="so101_real", runner_kind="classical", run_id="b")
    results = check_runs_comparable(a, b, load_conditions())
    by_id = {r.check_id: r.status for r in results}
    assert by_id["comparable.task"] is Status.PASS
    assert by_id["comparable.condition"] is Status.PASS
    assert by_id["comparable.environment"] is Status.PASS
    assert by_id["comparable.conditions_complete"] is Status.PENDING
    assert overall_status(results) is Status.PENDING


def test_a_different_condition_file_is_not_comparable(tmp_path: Path) -> None:
    a = make_record(tmp_path, run_id="a")
    b = make_record(tmp_path, run_id="b")
    b["artifacts"]["condition"]["sha256"] = HASH_B
    by_id = {r.check_id: r for r in check_runs_comparable(a, b)}
    assert by_id["comparable.condition"].failed
    assert "not comparable" in by_id["comparable.condition"].message


def test_different_environment_task_or_mjcf_is_not_comparable(tmp_path: Path) -> None:
    a = make_record(tmp_path, environment="mujoco_mps", run_id="a")
    b = make_record(tmp_path, environment="mujoco_gpu", run_id="b")
    b["task"]["layout"] = "layout40"
    b["artifacts"]["mjcf"]["sha256"] = HASH_A
    by_id = {r.check_id: r for r in check_runs_comparable(a, b)}
    assert by_id["comparable.environment"].failed
    assert by_id["comparable.task"].failed
    assert by_id["comparable.mjcf"].failed


def test_a_missing_condition_hash_is_pending_not_a_failure(tmp_path: Path) -> None:
    a = make_record(tmp_path, environment="so101_real", runner_kind="act", run_id="a")
    b = make_record(
        tmp_path,
        environment="so101_real",
        run_id="b",
        condition=Unavailable("evaluation predates the condition file"),
    )
    results = check_runs_comparable(a, b)
    assert {r.check_id: r.status for r in results}["comparable.condition"] is Status.PENDING
    assert overall_status(results) is Status.PENDING


def test_mjcf_is_only_compared_when_both_runs_have_one(tmp_path: Path) -> None:
    a = make_record(tmp_path, environment="so101_real", run_id="a")
    b = make_record(tmp_path, environment="so101_real", run_id="b", mjcf=Unavailable("not used"))
    by_id = {r.check_id: r.status for r in check_runs_comparable(a, b)}
    assert by_id["comparable.mjcf"] is Status.SKIPPED


def test_invalid_conditions_fail_the_comparison(tmp_path: Path) -> None:
    conditions = load_conditions()
    conditions["sources"].pop("control.sim_frame_dt_s")
    a = make_record(tmp_path, run_id="a")
    b = make_record(tmp_path, run_id="b")
    by_id = {r.check_id: r.status for r in check_runs_comparable(a, b, conditions)}
    assert by_id["comparable.conditions_valid"] is Status.FAIL


def test_empty_series_decide_nothing() -> None:
    assert check_joint_positions_in_range(LIMITS, {"wrist_flex": []}).status is Status.SKIPPED
    assert check_commanded_targets(LIMITS, {}, "so101_real").status is Status.SKIPPED


def test_a_run_where_no_check_decided_is_not_reported_as_a_pass(tmp_path: Path) -> None:
    record = make_record(tmp_path, environment="so101_real", mjcf=Unavailable("not used"))
    results = check_run(record)
    assert {r.status for r in results} == {Status.SKIPPED}
    assert overall_status(results) is Status.SKIPPED
    assert overall_status([]) is Status.SKIPPED


@pytest.mark.parametrize("bad", [None, "0.1", [0.1], True])
def test_a_non_numeric_cell_fails_instead_of_crashing(bad) -> None:
    assert check_joint_positions_in_range(LIMITS, {"wrist_flex": [0.0, bad]}).failed
    assert check_commanded_targets(LIMITS, {"wrist_flex": [bad]}, "so101_real").failed
