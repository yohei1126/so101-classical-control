"""Tests for ACT vs Classical comparison summary and export CLI (Issue #42)."""

from __future__ import annotations

import csv
from pathlib import Path

from so101_classical_control.eval.act_import import import_act_real_eval
from so101_classical_control.eval.comparison_summary import (
    export_comparison_bundle,
    load_records_from_dir,
    summarize_records,
)
from so101_classical_control.eval.preflight_cli import main as preflight_main
from so101_classical_control.eval.run_log import Unavailable, build_record, write_record


def _populate_act_fixture_dir(target_dir: Path) -> Path:
    logs_dir = Path(__file__).resolve().parent / "fixtures" / "act_real_eval" / "logs"
    for record in import_act_real_eval(logs_dir):
        write_record(record, target_dir)
    return target_dir


def test_summarize_and_export_comparison_bundle(tmp_path: Path) -> None:
    act_dir = _populate_act_fixture_dir(tmp_path / "act_real")
    act_records = load_records_from_dir(act_dir)
    assert len(act_records) == 2

    classical_dir = tmp_path / "classical_real"
    classical_record = build_record(
        environment="so101_real",
        runner_kind="classical",
        runner_name="classical_pick_and_place",
        task={"id": "sponge_to_paper_pick_and_place", "layout": "layout39"},
        control_hz=30.0,
        artifacts={
            "policy": Unavailable("classical control"),
            "condition": Unavailable("test fixture"),
            "mjcf": Unavailable("test fixture"),
            "calibration": Unavailable("test fixture"),
        },
        metrics={
            "success": True,
            "completion_time_s": 8.5,
            "final_sponge_position_m": None,
            "final_paper_position_m": None,
            "logged_steps": 255,
            "video_frames": None,
            "notes": None,
            "extra": {
                "dry_run": False,
                "joint_limit_clamps": 0,
                "delta_limit_trips": 0,
            },
        },
    )
    write_record(classical_record, classical_dir)

    groups = summarize_records([*act_records, classical_record])
    assert len(groups) == 2
    by_kind = {g.runner_kind: g for g in groups}
    assert by_kind["act"].n_runs == 2
    assert by_kind["act"].evaluated_runs == 0
    assert by_kind["act"].success_rate is None
    assert by_kind["classical"].n_runs == 1
    assert by_kind["classical"].evaluated_runs == 1
    assert by_kind["classical"].success_count == 1
    assert by_kind["classical"].success_rate == 1.0

    out_dir = tmp_path / "out"
    outputs = export_comparison_bundle(
        act_dir=act_dir,
        classical_dir=classical_dir,
        out_dir=out_dir,
    )
    assert outputs["markdown"].is_file()
    assert outputs["csv"].is_file()
    assert outputs["png"].is_file()
    assert outputs["png"].stat().st_size > 0

    md_text = outputs["markdown"].read_text(encoding="utf-8")
    assert "ACT (so101_real)" in md_text
    assert "Classical (so101_real)" in md_text
    assert "N/A (pending)" in md_text
    assert "`so101-preflight compare` Diagnostics" in md_text

    with outputs["csv"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    by_row_kind = {row["runner_kind"]: row for row in rows}
    assert by_row_kind["act"]["success_rate"] == ""
    assert by_row_kind["classical"]["success_rate"] == "1.0000"


def test_preflight_export_comparison_cli(tmp_path: Path) -> None:
    act_dir = _populate_act_fixture_dir(tmp_path / "act_real")
    out_dir = tmp_path / "cli_out"
    rc = preflight_main(
        [
            "export-comparison",
            "--act-dir",
            str(act_dir),
            "--classical-dir",
            str(tmp_path / "missing_classical"),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "comparison_summary.md").is_file()
    assert (out_dir / "comparison_summary.csv").is_file()
    assert (out_dir / "comparison_summary.png").is_file()
