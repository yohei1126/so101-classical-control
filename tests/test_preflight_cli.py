"""Command line entry point of the comparison preflight."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from preflight_helpers import make_record
from so101_classical_control.eval.preflight_cli import main
from so101_classical_control.eval.run_log import Unavailable, write_record


def test_validate_conditions_is_complete_and_exits_zero(capsys) -> None:
    assert main(["validate-conditions"]) == 0
    out = capsys.readouterr().out
    assert "[PENDING]" not in out
    assert "valid: True; pending values: 0" in out


def test_strict_still_succeeds_when_nothing_is_pending() -> None:
    assert main(["validate-conditions", "--strict"]) == 0


def test_invalid_condition_file_exits_one(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": "conditions/1"}), encoding="utf-8")
    assert main(["validate-conditions", "--conditions", str(bad)]) == 1
    assert "missing required value" in capsys.readouterr().out


def test_check_run_with_a_clean_trajectory(tmp_path: Path, capsys) -> None:
    record_path = write_record(make_record(tmp_path), tmp_path / "runs")
    trajectory = tmp_path / "traj.json"
    trajectory.write_text(
        json.dumps(
            {
                "unit": "rad",
                "joint_names": ["wrist_flex", "elbow_flex"],
                "measured_positions": [[0.0, 0.1], [0.5, -0.2]],
                "commanded_targets": [[0.0, 0.1], [0.5, -0.2]],
            }
        ),
        encoding="utf-8",
    )
    code = main(["check-run", "--record", str(record_path), "--trajectory", str(trajectory)])
    assert code == 0
    assert "[PASS   ] joint_limits.range" in capsys.readouterr().out


def test_check_run_with_an_overshoot_exits_one(tmp_path: Path, capsys) -> None:
    record_path = write_record(make_record(tmp_path), tmp_path / "runs")
    trajectory = tmp_path / "traj.json"
    trajectory.write_text(
        json.dumps({"unit": "rad", "joint_names": ["wrist_flex"], "measured_positions": [[1.673]]}),
        encoding="utf-8",
    )
    code = main(["check-run", "--record", str(record_path), "--trajectory", str(trajectory)])
    assert code == 1
    assert "overall: fail" in capsys.readouterr().out


def test_trajectory_unit_must_be_radians(tmp_path: Path, capsys) -> None:
    record_path = write_record(make_record(tmp_path), tmp_path / "runs")
    trajectory = tmp_path / "traj.json"
    trajectory.write_text(
        json.dumps({"unit": "deg", "joint_names": ["wrist_flex"], "measured_positions": [[5.0]]}),
        encoding="utf-8",
    )
    assert main(["check-run", "--record", str(record_path), "--trajectory", str(trajectory)]) == 2
    assert "rad" in capsys.readouterr().err


def test_compare_two_records(tmp_path: Path, capsys) -> None:
    a = write_record(make_record(tmp_path, run_id="a"), tmp_path / "runs")
    b = write_record(make_record(tmp_path, run_id="b"), tmp_path / "runs")
    assert main(["compare", "--a", str(a), "--b", str(b)]) == 0
    assert main(["compare", "--a", str(a), "--b", str(b), "--strict"]) == 0
    assert "comparable.conditions_complete" in capsys.readouterr().out


def test_missing_record_exits_two(tmp_path: Path, capsys) -> None:
    assert main(["check-run", "--record", str(tmp_path / "none.json")]) == 2
    assert "error:" in capsys.readouterr().err


def test_a_subcommand_is_required() -> None:
    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 2


def test_a_run_where_nothing_was_checked_passes_unless_strict(tmp_path: Path, capsys) -> None:
    record = make_record(
        tmp_path, environment="so101_real", mjcf=Unavailable("not used"), run_id="empty"
    )
    path = write_record(record, tmp_path / "runs")
    assert main(["check-run", "--record", str(path)]) == 0
    assert "overall: skipped" in capsys.readouterr().out
    assert main(["check-run", "--record", str(path), "--strict"]) == 1


def test_check_run_dynamics_passes_slow_and_fails_fast(tmp_path: Path, capsys) -> None:
    record_path = write_record(make_record(tmp_path), tmp_path / "runs")
    slow_traj = tmp_path / "slow.json"
    slow_traj.write_text(
        json.dumps(
            {
                "unit": "rad",
                "dt_s": 0.1,
                "joint_names": ["shoulder_lift", "elbow_flex"],
                "commanded_targets": [[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0]],
            }
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "check-run",
            "--record",
            str(record_path),
            "--trajectory",
            str(slow_traj),
            "--check-dynamics",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASS   ] dynamics.torque_within_limits" in out

    fast_traj = tmp_path / "fast.json"
    fast_traj.write_text(
        json.dumps(
            {
                "unit": "rad",
                "dt_s": 1e-5,
                "joint_names": ["shoulder_lift", "elbow_flex"],
                "commanded_targets": [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]],
            }
        ),
        encoding="utf-8",
    )
    code_fast = main(
        [
            "check-run",
            "--record",
            str(record_path),
            "--trajectory",
            str(fast_traj),
            "--check-dynamics",
        ]
    )
    assert code_fast == 1
    out_fast = capsys.readouterr().out
    assert "[FAIL   ] dynamics.torque_within_limits" in out_fast


def test_check_dynamics_without_trajectory_exits_two(tmp_path: Path, capsys) -> None:
    record_path = write_record(make_record(tmp_path), tmp_path / "runs")
    assert main(["check-run", "--record", str(record_path), "--check-dynamics"]) == 2
    assert "--trajectory" in capsys.readouterr().err


def test_a_null_trajectory_cell_is_reported_not_a_traceback(tmp_path: Path, capsys) -> None:
    record_path = write_record(make_record(tmp_path), tmp_path / "runs")
    trajectory = tmp_path / "traj.json"
    trajectory.write_text(
        json.dumps({"unit": "rad", "joint_names": ["wrist_flex"], "measured_positions": [[None]]}),
        encoding="utf-8",
    )
    assert main(["check-run", "--record", str(record_path), "--trajectory", str(trajectory)]) == 1
    assert "overall: fail" in capsys.readouterr().out


def test_import_act_writes_run_records(tmp_path: Path, capsys) -> None:
    source = Path(__file__).resolve().parent / "fixtures" / "act_real_eval"
    out = tmp_path / "imported"
    assert main(["import-act", "--source", str(source), "--out", str(out)]) == 0
    written = list(out.glob("*.json"))
    assert len(written) == 2
    assert "imported 2 run record(s)" in capsys.readouterr().out


def test_import_act_missing_source_exits_two_without_a_traceback(tmp_path: Path, capsys) -> None:
    code = main(
        ["import-act", "--source", str(tmp_path / "missing"), "--out", str(tmp_path / "out")]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err
