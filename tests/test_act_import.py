"""The ACT real-eval import is a documented stub; it must not produce data."""

from __future__ import annotations

from pathlib import Path

import pytest

from so101_classical_control.eval import act_import
from so101_classical_control.eval.run_log import ARTIFACT_SLOTS, METRIC_FIELDS


def test_import_is_pending_and_reads_nothing(tmp_path: Path) -> None:
    with pytest.raises(act_import.ImportPending, match="Mac online"):
        act_import.import_act_real_eval(tmp_path / "does-not-exist")


def test_mapping_covers_every_field_the_source_results_must_supply() -> None:
    # schema_version, run_id, calibration_bound_mjcf_sha256, notes, logged_steps and
    # video_frames are written by the runner or logger, not read from the ACT results.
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
        *(
            f"metrics.{name}"
            for name in METRIC_FIELDS
            if name not in ("notes", "logged_steps", "video_frames")
        ),
    }
    assert set(act_import.FIELD_MAPPING) == expected


def test_mapping_holds_descriptions_only_no_metric_values() -> None:
    assert all(isinstance(text, str) for text in act_import.FIELD_MAPPING.values())
    pending = [k for k, v in act_import.FIELD_MAPPING.items() if v.startswith("保留")]
    assert {"metrics.success", "metrics.extra", "control_hz", "timestamp_utc"} <= set(pending)
