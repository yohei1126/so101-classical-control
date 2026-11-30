"""Condition file: sources, pending (保留) values, and agreement with the repository."""

from __future__ import annotations

import copy

import mujoco
import pytest

from so101_classical_control.eval.conditions import (
    DEFAULT_CONDITIONS_PATH,
    file_sha256,
    load_conditions,
    lookup,
    resolve_mjcf_path,
    validate_conditions,
)
from so101_classical_control.sim import l03_demo
from so101_classical_control.sim.backend import SimBackend

# The six real-robot fields were filled from public commit 60bfe80 and the
# Applied1 notes/report (local course repo); the shipped file should be complete.
EXPECTED_PENDING: set[str] = set()


@pytest.fixture
def conditions() -> dict:
    return load_conditions()


def test_shipped_file_is_valid_and_complete(conditions) -> None:
    report = validate_conditions(conditions)
    assert report.errors == ()
    assert report.ok
    assert report.pending == ()
    assert report.complete
    assert conditions["pending"] == []


def test_real_values_are_the_sourced_numbers_not_radians_inventions(conditions) -> None:
    home = lookup(conditions, "initial_pose.real_commanded_home")
    assert home["arm_unit"] == "deg"
    assert home["values"] == {
        "shoulder_pan": -4.0,
        "shoulder_lift": -67.0,
        "elbow_flex": 92.0,
        "wrist_flex": 64.0,
        "wrist_roll": -9.0,
        "gripper": 32.0,
    }
    # Must not look like a silent deg-to-rad conversion of the home target.
    assert home["values"]["shoulder_lift"] == -67.0
    placement = lookup(conditions, "layout_geometry.real_sponge_paper_placement")
    assert placement["sot_id"] == "2026-11-29"
    assert placement["table_width_cm"] == 140.0
    assert placement["sponge"]["width_cm"] == 6.5
    assert placement["sponge"]["depth_cm"] == 10.5
    assert placement["paper"]["width_cm"] == 20.5
    assert placement["paper"]["depth_cm"] == 30.0
    assert placement["sim_frame_xy_m"]["sponge"] == [0.427, -0.085]
    assert placement["sim_frame_xy_m"]["paper"] == [0.393, 0.122]
    assert placement["sim_frame_xy_m"]["top_camera"] == [0.348, -0.085]

    applied1 = lookup(conditions, "layout_geometry.applied1_20261026_record")
    assert applied1["sot_id"] == "2026-10-26"
    assert applied1["paper"]["from_right_cm"] == 69.0
    assert applied1["sponge"]["from_front_cm"] == 44.0
    assert applied1["sim_frame_xy_m"]["sponge"] == [0.44, -0.125]
    assert lookup(conditions, "time_limit_s") == 30.0
    assert lookup(conditions, "control.real_hz") == 30.0
    assert lookup(conditions, "calibration.real_reference")["sha256"].startswith("5bf21669")
    assert "visual" in lookup(conditions, "goal.real_success")["rule"]


def test_hash_of_condition_file_is_stable() -> None:
    assert file_sha256(DEFAULT_CONDITIONS_PATH) == file_sha256(DEFAULT_CONDITIONS_PATH)
    assert len(file_sha256(DEFAULT_CONDITIONS_PATH)) == 64


def test_value_without_source_is_an_error(conditions) -> None:
    del conditions["sources"]["control.sim_frame_dt_s"]
    errors = validate_conditions(conditions).errors
    assert any("control.sim_frame_dt_s has a value but no source" in e for e in errors)


def test_null_without_pending_entry_is_an_error(conditions) -> None:
    conditions["time_limit_s"] = None
    errors = validate_conditions(conditions).errors
    assert any("time_limit_s is null but has no pending" in e for e in errors)


def test_filled_value_with_leftover_pending_entry_is_an_error(conditions) -> None:
    conditions["pending"] = [{"path": "time_limit_s", "status": "保留", "reason": "stale entry"}]
    errors = validate_conditions(conditions).errors
    assert any("time_limit_s is filled in" in e for e in errors)


def test_pending_entry_needs_status_and_reason(conditions) -> None:
    broken = copy.deepcopy(conditions)
    broken["time_limit_s"] = None
    broken["control"]["real_hz"] = None
    broken["pending"] = [
        {"path": "time_limit_s", "status": "TODO", "reason": "x"},
        {"path": "control.real_hz", "status": "保留", "reason": " "},
    ]
    errors = validate_conditions(broken).errors
    assert any("status must be" in e for e in errors)
    assert any("a reason is required" in e for e in errors)


def test_missing_required_value_is_an_error(conditions) -> None:
    del conditions["control"]["real_hz"]
    errors = validate_conditions(conditions).errors
    assert any("missing required value: control.real_hz" in e for e in errors)


def test_dangling_source_is_an_error(conditions) -> None:
    conditions["sources"]["nowhere.at.all"] = "x"
    assert any("nowhere.at.all" in e for e in validate_conditions(conditions).errors)


@pytest.mark.parametrize("bad", [0, -1.0, "fast", True])
def test_sim_timestep_must_be_a_positive_number(conditions, bad) -> None:
    conditions["control"]["sim_frame_dt_s"] = bad
    assert validate_conditions(conditions).errors


def test_clearing_a_sourced_value_without_a_pending_entry_is_an_error(conditions) -> None:
    conditions["time_limit_s"] = None
    errors = validate_conditions(conditions).errors
    assert any("time_limit_s is null but has no pending" in e for e in errors)
    assert not validate_conditions(conditions).complete


def test_sim_initial_pose_is_what_simbackend_starts_with(conditions) -> None:
    expected = lookup(conditions, "initial_pose.sim_joint_positions_rad")
    with SimBackend() as backend:
        assert backend.read_joint_positions() == expected


def test_sim_numbers_match_the_code_they_cite(conditions) -> None:
    success = lookup(conditions, "goal.sim_success")
    assert lookup(conditions, "control.sim_frame_dt_s") == l03_demo.FRAME_DT
    assert tuple(success["sponge_half_extents_m"]) == l03_demo.SPONGE_HALF_EXTENTS
    assert tuple(success["paper_half_extents_m"]) == l03_demo.PAPER_HALF_EXTENTS
    assert success["rest_height_m"] == l03_demo.REST_HEIGHT


def test_mjcf_reference_resolves_and_timestep_matches(conditions) -> None:
    path = resolve_mjcf_path(conditions)
    assert path.is_file()
    model = mujoco.MjModel.from_xml_path(str(path))
    assert model.opt.timestep == lookup(conditions, "control.sim_model_timestep_s")


def test_act_policy_is_fixed_and_not_retrained(conditions) -> None:
    act = lookup(conditions, "policy.act")
    assert act["name"] == "act_so101_layout39_lighttrim_40_mix0.5_20261028/last.pt"
    assert act["retrain"] is False
