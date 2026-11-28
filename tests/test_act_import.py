"""Import of Applied1 ACT live-eval logs into the shared run-record schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from so101_classical_control.eval import act_import
from so101_classical_control.eval.run_log import ARTIFACT_SLOTS, METRIC_FIELDS, validate_record

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "act_real_eval"
COPIED_L2 = FIXTURE / "logs" / "act_live_20261030_051423.log"
COPIED_L3 = FIXTURE / "logs" / "act_live_20261030_051750.log"
SYNTHETIC = FIXTURE / "synthetic" / "act_live_20990101_000000.log"


def test_missing_directory_is_still_pending() -> None:
    with pytest.raises(act_import.ImportPending, match="not present"):
        act_import.import_act_real_eval(Path("/no/such/act-eval-dir"))


def test_mapping_covers_every_field_the_source_results_must_supply() -> None:
    # schema_version, run_id, calibration_bound_mjcf_sha256, and video_frames
    # are written by the runner or logger, not read from the ACT results.
    expected = {
        "environment",
        "runner.kind",
        "runner.name",
        "task.id",
        "task.layout",
        "source.kind",
        "source.origin",
        "timestamp_utc",
        "control_hz",
        *(f"artifacts.{slot}" for slot in ARTIFACT_SLOTS),
        *(f"metrics.{name}" for name in METRIC_FIELDS if name != "video_frames"),
    }
    assert set(act_import.FIELD_MAPPING) == expected


def test_copied_log_numbers_are_preserved_and_timestamp_is_utc() -> None:
    parsed = act_import.parse_act_live_log(COPIED_L2)
    # Copied from lerobot-hw/outputs/logs/act_live_20261030_051423.log
    assert parsed["timestamp_utc"] == "2026-10-29T21:14:23Z"
    assert parsed["args"]["fps"] == 30.0
    assert parsed["args"]["episode_time_s"] == 30.0
    assert parsed["args"]["temporal_ensemble"] is False
    assert parsed["done"] == {
        "logged_steps": 770,
        "infer_ms_mean": 4.8,
        "infer_ms_p50": 0.0,
        "infer_ms_max": 259.7,
    }
    assert parsed["measured_start_joint_positions"] == {
        "shoulder_pan": -3.65,
        "shoulder_lift": -66.73,
        "elbow_flex": 92.31,
        "wrist_flex": 63.87,
        "wrist_roll": -8.75,
        "gripper": 32.28,
    }


def test_import_uses_sidecar_success_and_does_not_invent_a_duration() -> None:
    records = act_import.import_act_real_eval(FIXTURE)
    assert [r["timestamp_utc"] for r in records] == [
        "2026-10-29T21:14:23Z",
        "2026-10-29T21:17:50Z",
    ]
    for record in records:
        assert validate_record(record) == []
        assert record["environment"] == "so101_real"
        assert record["source"]["kind"] == "imported"
        assert record["control_hz"] == 30.0
        assert record["metrics"]["completion_time_s"] is None
        assert record["metrics"]["final_sponge_position_m"] is None
        assert record["artifacts"]["mjcf"]["sha256"] is None
        assert "lerobot-hw" in (record["artifacts"]["policy"]["reason"] or "")
    assert records[0]["metrics"]["success"] is True
    assert records[0]["metrics"]["logged_steps"] == 770
    assert records[0]["metrics"]["extra"]["setting"] == "L2"
    assert records[1]["metrics"]["success"] is False
    assert records[1]["metrics"]["notes"] == [
        "recorded as a failure in the 2026-10-30 notes and in the video filename"
    ]
    assert records[1]["metrics"]["extra"]["temporal_ensemble"] is True
    assert records[1]["metrics"]["extra"]["logged_steps"] == 882


def test_without_a_sidecar_success_stays_null() -> None:
    records = act_import.import_act_real_eval(FIXTURE / "logs")
    assert all(record["metrics"]["success"] is None for record in records)


def test_synthetic_log_is_labelled_and_parses(tmp_path: Path) -> None:
    parsed = act_import.parse_act_live_log(SYNTHETIC)
    assert parsed["args"]["device"] == "cpu"
    assert parsed["done"]["logged_steps"] == 1
    assert parsed["timestamp_utc"] == "2098-12-31T16:00:00Z"


def test_empty_logs_directory_raises(tmp_path: Path) -> None:
    (tmp_path / "logs").mkdir()
    with pytest.raises(FileNotFoundError, match="no act_live_"):
        act_import.import_act_real_eval(tmp_path)


def test_readable_policy_path_is_stored_without_directories_above_lerobot_hw(
    tmp_path: Path,
) -> None:
    hw = tmp_path / "lerobot-hw" / "outputs"
    hw.mkdir(parents=True)
    checkpoint = hw / "last.pt"
    checkpoint.write_bytes(b"not a real policy")
    log = tmp_path / "act_live_20261030_051423.log"
    text = COPIED_L2.read_text(encoding="utf-8")
    old = "lerobot-hw/outputs/act_so101_layout39_lighttrim_40_mix0.5_20261028/step_22500.pt"
    text = text.replace(old, str(checkpoint))
    log.write_text(text, encoding="utf-8")
    record = act_import.import_act_real_eval(tmp_path)[0]
    path = record["artifacts"]["policy"]["path"]
    assert path is not None
    assert path.startswith("lerobot-hw/")
    assert str(tmp_path) not in path
    assert record["artifacts"]["policy"]["sha256"] is not None


def test_explicit_missing_trials_file_is_an_error(tmp_path: Path) -> None:
    dest = tmp_path / "logs"
    dest.mkdir()
    (dest / COPIED_L2.name).write_text(COPIED_L2.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="trials sidecar not found"):
        act_import.import_act_real_eval(
            tmp_path, logs_dir=dest, trials_path=tmp_path / "missing.json"
        )
