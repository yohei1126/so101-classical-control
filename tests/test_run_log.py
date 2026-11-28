"""Run records: one schema, hashes of real files, metrics stored as given."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from preflight_helpers import SCENE, make_record
from so101_classical_control.eval.conditions import DEFAULT_CONDITIONS_PATH
from so101_classical_control.eval.run_log import (
    ARTIFACT_SLOTS,
    METRIC_FIELDS,
    Unavailable,
    build_record,
    load_record,
    utc_timestamp,
    validate_record,
    write_record,
)

finite = st.floats(allow_nan=False, allow_infinity=False, width=64)
position = st.lists(finite, min_size=3, max_size=3)
metrics_strategy = st.fixed_dictionaries(
    {
        "success": st.none() | st.booleans(),
        "completion_time_s": st.none() | finite,
        "final_sponge_position_m": st.none() | position,
        "final_paper_position_m": st.none() | position,
        "logged_steps": st.none() | st.integers(0, 10**6),
        "video_frames": st.none() | st.integers(0, 10**6),
        "notes": st.none() | st.lists(st.text(max_size=20), max_size=3),
        "extra": st.none() | st.dictionaries(st.text(min_size=1, max_size=8), finite, max_size=3),
    }
)


def test_artifact_hashes_are_sha256_of_the_files(tmp_path: Path) -> None:
    record = make_record(
        tmp_path, runner_kind="act", environment="so101_real", mjcf=Unavailable("n/a")
    )
    for slot, path in (("policy", tmp_path / "last.pt"), ("condition", DEFAULT_CONDITIONS_PATH)):
        assert record["artifacts"][slot]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert record["artifacts"][slot]["path"] == str(path)
    assert record["artifacts"]["mjcf"] == {"path": None, "sha256": None, "reason": "n/a"}


def test_same_schema_for_act_and_classical(tmp_path: Path) -> None:
    act = make_record(tmp_path, runner_kind="act", environment="so101_real")
    classical = make_record(tmp_path, runner_kind="classical", environment="so101_real")
    assert set(act) == set(classical)
    assert set(act["metrics"]) == set(classical["metrics"]) == set(METRIC_FIELDS)
    assert set(act["artifacts"]) == set(classical["artifacts"]) == set(ARTIFACT_SLOTS)


def test_unreported_metrics_stay_null(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    assert all(value is None for value in record["metrics"].values())


@settings(max_examples=60, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(metrics=metrics_strategy)
def test_metrics_are_stored_and_reloaded_exactly(tmp_path_factory, metrics) -> None:
    folder = tmp_path_factory.mktemp("rec")
    record = make_record(folder, metrics=metrics, run_id="roundtrip")
    assert record["metrics"] == metrics
    path = write_record(record, folder / "out")
    assert load_record(path)["metrics"] == metrics


def test_unknown_metric_name_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown metric fields"):
        make_record(tmp_path, metrics={"success_rate": 0.5})


@pytest.mark.parametrize(
    "metrics",
    [
        {"success": "yes"},
        {"completion_time_s": float("nan")},
        {"final_sponge_position_m": [0.0, 1.0]},
        {"logged_steps": -1},
        {"video_frames": 1.5},
        {"notes": "text"},
    ],
)
def test_bad_metric_values_are_rejected(tmp_path: Path, metrics) -> None:
    with pytest.raises(ValueError, match="invalid run record"):
        make_record(tmp_path, metrics=metrics)


def test_all_four_artifact_slots_are_required(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly"):
        build_record(
            environment="mujoco_mps",
            runner_kind="classical",
            runner_name="x",
            artifacts={"condition": DEFAULT_CONDITIONS_PATH, "mjcf": SCENE},
            metrics={},
        )


def test_unavailable_artifact_needs_a_reason(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reason"):
        make_record(tmp_path, mjcf=Unavailable(" "))


def test_missing_artifact_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        make_record(tmp_path, mjcf=tmp_path / "missing.xml")


def test_environment_and_runner_are_closed_sets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="environment"):
        make_record(tmp_path, environment="mujoco_cpu")
    with pytest.raises(ValueError, match="runner.kind"):
        make_record(tmp_path, runner_kind="human")


def test_write_refuses_to_overwrite(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    write_record(record, tmp_path / "runs")
    with pytest.raises(FileExistsError):
        write_record(record, tmp_path / "runs")


def test_written_file_is_plain_json_with_the_schema_tag(tmp_path: Path) -> None:
    path = write_record(make_record(tmp_path), tmp_path / "runs")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "run-record/1"
    assert data["timestamp_utc"].endswith("Z")
    assert validate_record(data) == []


def test_default_timestamp_is_utc_iso() -> None:
    assert len(utc_timestamp()) == len("2026-11-28T10:00:00Z")


def test_imported_record_fits_the_same_schema(tmp_path: Path) -> None:
    record = build_record(
        environment="so101_real",
        runner_kind="act",
        runner_name="act_so101_layout39_lighttrim_40_mix0.5_20261028/last.pt",
        artifacts={
            "policy": Unavailable("hash not available from this machine"),
            "condition": Unavailable("evaluation predates the condition file"),
            "mjcf": Unavailable("ACT on the real robot does not use an MJCF"),
            "calibration": Unavailable("not recorded"),
        },
        metrics={"extra": {"example_name": 1.0}},
        task={"id": "sponge_to_paper_pick_and_place", "layout": "layout39"},
        imported_from="outside this repository",
    )
    assert record["source"] == {"kind": "imported", "origin": "outside this repository"}
    assert validate_record(record) == []


def test_record_without_hash_or_reason_is_invalid(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    record["artifacts"]["calibration"]["reason"] = None
    assert any("needs a reason" in e for e in validate_record(record))


def test_slot_with_a_path_but_no_hash_is_invalid(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    record["artifacts"]["calibration"]["path"] = "somewhere/cal.json"
    assert any("path but no hash" in e for e in validate_record(record))


def test_hashed_slot_must_not_carry_a_reason(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    record["artifacts"]["mjcf"]["reason"] = "stray"
    assert any("reason must be null" in e for e in validate_record(record))


def test_native_record_must_not_name_an_origin(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    record["source"]["origin"] = "somewhere"
    assert any("source.origin null" in e for e in validate_record(record))


def test_extra_must_be_finite_json(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="metrics.extra"):
        make_record(tmp_path, metrics={"extra": {"x": float("nan")}})
    with pytest.raises(ValueError, match="metrics.extra"):
        make_record(tmp_path, metrics={"extra": [1.0]})


@pytest.mark.parametrize("stamp", ["2026-13-40T99:99:99Z", "2026-02-30T00:00:00Z"])
def test_impossible_timestamps_are_rejected(tmp_path: Path, stamp: str) -> None:
    record = make_record(tmp_path)
    record["timestamp_utc"] = stamp
    assert any("timestamp_utc" in e for e in validate_record(record))
