"""Condition file: sources, pending (保留) values, and agreement with the repository."""

from __future__ import annotations

import copy

import mujoco
import pytest

from so101_classical_control.eval.conditions import (
    DEFAULT_CONDITIONS_PATH,
    PENDING_STATUS,
    file_sha256,
    load_conditions,
    lookup,
    resolve_mjcf_path,
    validate_conditions,
)
from so101_classical_control.sim import l03_demo
from so101_classical_control.sim.backend import SimBackend

EXPECTED_PENDING = {
    "layout_geometry.real_sponge_paper_placement",
    "initial_pose.real_joint_positions_rad",
    "goal.real_success",
    "time_limit_s",
    "control.real_hz",
    "calibration.real_reference",
}


@pytest.fixture
def conditions() -> dict:
    return load_conditions()


def test_shipped_file_is_valid_and_reports_its_pending_values(conditions) -> None:
    report = validate_conditions(conditions)
    assert report.errors == ()
    assert report.ok
    assert {item.path for item in report.pending} == EXPECTED_PENDING
    assert not report.complete
    assert all(item.reason for item in report.pending)
    assert all(entry["status"] == PENDING_STATUS for entry in conditions["pending"])


def test_pending_values_are_null_not_guesses(conditions) -> None:
    for path in EXPECTED_PENDING:
        assert lookup(conditions, path) is None


def test_hash_of_condition_file_is_stable() -> None:
    assert file_sha256(DEFAULT_CONDITIONS_PATH) == file_sha256(DEFAULT_CONDITIONS_PATH)
    assert len(file_sha256(DEFAULT_CONDITIONS_PATH)) == 64


def test_value_without_source_is_an_error(conditions) -> None:
    del conditions["sources"]["control.sim_frame_dt_s"]
    errors = validate_conditions(conditions).errors
    assert any("control.sim_frame_dt_s has a value but no source" in e for e in errors)


def test_null_without_pending_entry_is_an_error(conditions) -> None:
    conditions["pending"] = [p for p in conditions["pending"] if p["path"] != "time_limit_s"]
    errors = validate_conditions(conditions).errors
    assert any("time_limit_s is null but has no pending" in e for e in errors)


def test_filled_value_with_leftover_pending_entry_is_an_error(conditions) -> None:
    conditions["time_limit_s"] = 30
    errors = validate_conditions(conditions).errors
    assert any("time_limit_s is filled in" in e for e in errors)


def test_pending_entry_needs_status_and_reason(conditions) -> None:
    broken = copy.deepcopy(conditions)
    broken["pending"][0]["status"] = "TODO"
    broken["pending"][1]["reason"] = " "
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


def test_filling_every_pending_value_makes_the_file_complete(conditions) -> None:
    # A synthetic completion that only exercises the validator, not real data.
    conditions["pending"] = []
    conditions["layout_geometry"]["real_sponge_paper_placement"] = "x"
    conditions["initial_pose"]["real_joint_positions_rad"] = [0.0]
    conditions["goal"]["real_success"] = "x"
    conditions["time_limit_s"] = 1
    conditions["control"]["real_hz"] = 1
    conditions["calibration"]["real_reference"] = "x"
    for path in EXPECTED_PENDING:
        conditions["sources"][path] = "test"
    assert validate_conditions(conditions).complete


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
