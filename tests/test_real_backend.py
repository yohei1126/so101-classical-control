"""Deterministic tests for RealBackend, safety limits, and dry-run CLI (Issue #42)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import pytest

from so101_classical_control.backend import JOINT_NAMES
from so101_classical_control.eval.run_log import load_record
from so101_classical_control.goals import GRIPPER_OPEN_RAD
from so101_classical_control.real import RealBackend
from so101_classical_control.real.backend import (
    DEFAULT_CONTROL_HZ,
    GRIPPER_RANGE_RAD,
    MAX_STEP_DELTA_RAD,
    REAL_JOINT_LIMIT_SPECS,
    REAL_JOINT_LIMITS_RAD,
    lerobot_to_radians,
    radians_to_lerobot,
    real_home_pose_rad,
)
from so101_classical_control.real.cli import (
    dry_run_main,
    real_run_main,
    run_home_only_on_real_backend,
    run_layout39_on_real_backend,
)
from so101_classical_control.sim.scene import scene_xml_path


class FakeMotorBus:
    """Minimal fake motor bus tracking torque state."""

    def __init__(self) -> None:
        self.torque_enabled = False
        self.disable_torque_calls = 0

    def disable_torque(self) -> None:
        self.disable_torque_calls += 1
        self.torque_enabled = False


class FakeSO101Robot:
    """In-memory fake LeRobot ``SO101Follower`` bus for deterministic safety tests."""

    def __init__(
        self,
        *,
        calibrated: bool = True,
        connect_error: Exception | None = None,
    ) -> None:
        self.is_connected = False
        self.is_calibrated = calibrated
        self.connect_error = connect_error
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.bus = FakeMotorBus()
        self.sent_actions: list[dict[str, float]] = []
        self.state: dict[str, float] = {
            "shoulder_pan.pos": -4.0,
            "shoulder_lift.pos": -67.0,
            "elbow_flex.pos": 92.0,
            "wrist_flex.pos": 64.0,
            "wrist_roll.pos": -9.0,
            "gripper.pos": 32.0,
        }

    def connect(self, calibrate: bool = True) -> None:
        self.connect_calls += 1
        # Mimics SO101Follower.connect(calibrate=False) -> configure() enabling torque.
        self.bus.torque_enabled = True
        self.is_connected = True
        if self.connect_error is not None:
            raise self.connect_error

    def get_observation(self) -> dict[str, Any]:
        return dict(self.state)

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        sent = {k: float(v) for k, v in action.items()}
        self.sent_actions.append(sent)
        self.state.update(sent)
        return sent

    def disconnect(self) -> None:
        self.disconnect_calls += 1
        self.is_connected = False


def _write_fake_calibration(path: Path) -> Path:
    payload = {
        name: {
            "id": index + 1,
            "drive_mode": 0,
            "homing_offset": 0,
            "range_min": 0,
            "range_max": 4095,
        }
        for index, name in enumerate(JOINT_NAMES)
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_real_joint_limit_specs_match_mjcf_and_hold_gripper_open() -> None:
    model = mujoco.MjModel.from_xml_path(str(scene_xml_path()))
    for name, spec in REAL_JOINT_LIMIT_SPECS.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        mjcf_low, mjcf_high = (float(x) for x in model.jnt_range[joint_id])
        assert spec.mjcf_low_rad == pytest.approx(mjcf_low, abs=1e-7)
        assert spec.mjcf_high_rad == pytest.approx(mjcf_high, abs=1e-7)
        assert spec.low_rad >= mjcf_low
        assert spec.high_rad <= mjcf_high

    grip_low, grip_high = REAL_JOINT_LIMITS_RAD["gripper"]
    assert grip_low == 0.0
    assert grip_low <= GRIPPER_OPEN_RAD <= grip_high


def test_missing_calibration_refuses_to_start(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    fake = FakeSO101Robot(calibrated=True)
    backend = RealBackend(dry_run=False, calibration_path=missing, robot=fake)

    with pytest.raises(RuntimeError, match="calibration file not found"):
        backend.connect()
    assert fake.connect_calls == 0

    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    uncal_fake = FakeSO101Robot(calibrated=False)
    backend2 = RealBackend(dry_run=False, calibration_path=cal_file, robot=uncal_fake)
    with pytest.raises(RuntimeError, match="not calibrated"):
        backend2.connect()
    assert uncal_fake.disconnect_calls == 1


def test_commands_are_clamped_to_sourced_limits(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = FakeSO101Robot()
    with RealBackend(
        dry_run=False,
        calibration_path=cal_file,
        robot=fake,
        max_step_delta_rad=10.0,  # isolate joint-limit clamp from delta limiter
    ) as backend:
        backend.connect()
        backend.command_joint_targets({"shoulder_pan": 5.0, "gripper": -0.5})
        backend.command_joint_targets({"gripper": 2.5})

    assert backend.safety_stats.joint_limit_clamps == 3
    first = fake.sent_actions[0]
    assert math.radians(first["shoulder_pan.pos"]) == pytest.approx(
        REAL_JOINT_LIMITS_RAD["shoulder_pan"][1], abs=1e-6
    )
    assert first["gripper.pos"] == pytest.approx(0.0, abs=1e-6)

    second = fake.sent_actions[1]
    assert (second["gripper.pos"] / 100.0) * GRIPPER_RANGE_RAD == pytest.approx(
        REAL_JOINT_LIMITS_RAD["gripper"][1], abs=1e-5
    )


def test_per_step_delta_limit_trips_and_rate_limits(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = FakeSO101Robot()
    max_delta = 0.05
    with RealBackend(
        dry_run=False,
        calibration_path=cal_file,
        robot=fake,
        max_step_delta_rad=max_delta,
    ) as backend:
        backend.connect()
        start = backend.read_joint_positions()
        backend.command_joint_targets({"shoulder_pan": start["shoulder_pan"] + 0.5})

    assert backend.safety_stats.delta_limit_trips == 1
    assert backend.safety_stats.max_observed_step_delta_rad == pytest.approx(max_delta, abs=1e-9)
    assert math.radians(fake.sent_actions[0]["shoulder_pan.pos"]) == pytest.approx(
        start["shoulder_pan"] + max_delta, abs=1e-6
    )


def test_dry_run_never_opens_or_writes_bus(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = FakeSO101Robot()
    with RealBackend(dry_run=True, calibration_path=cal_file, robot=fake) as backend:
        backend.connect()
        start = backend.read_joint_positions()
        backend.command_joint_targets({"shoulder_pan": start["shoulder_pan"] + 0.01})
        backend.step(0.02)

    assert fake.connect_calls == 0
    assert fake.sent_actions == []
    assert fake.disconnect_calls == 0
    assert backend.safety_stats.commands_logged == 1


def test_dry_run_default_layout39_produces_run_record_1(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    out_dir = tmp_path / "dry_out"

    with RealBackend(dry_run=True, calibration_path=cal_file) as backend:
        record, record_path, commands_path = run_layout39_on_real_backend(
            backend, out_dir=out_dir
        )

    assert record_path is not None and record_path.is_file()
    assert commands_path is not None and commands_path.is_file()
    loaded = load_record(record_path)
    assert loaded["schema_version"] == "run-record/1"
    assert loaded["environment"] == "so101_real"
    assert loaded["control_hz"] == pytest.approx(30.0)
    assert loaded["metrics"]["extra"]["backend"] == "so101_real"
    assert loaded["metrics"]["extra"]["dry_run"] is True
    assert loaded["metrics"]["extra"]["commands_logged"] == len(
        json.loads(commands_path.read_text(encoding="utf-8"))
    )
    assert loaded["metrics"]["extra"]["commands_logged"] > 0
    assert loaded["metrics"]["extra"]["max_observed_step_delta_rad"] <= MAX_STEP_DELTA_RAD + 1e-9

    traj_path = out_dir / f"{loaded['run_id']}_trajectory.json"
    assert traj_path.is_file()
    traj_payload = json.loads(traj_path.read_text(encoding="utf-8"))
    assert traj_payload["unit"] == "rad"
    assert len(traj_payload["measured_positions"]) == loaded["metrics"]["logged_steps"]

    from so101_classical_control.eval.preflight_cli import main as preflight_main

    assert (
        preflight_main(
            [
                "check-run",
                "--record",
                str(record_path),
                "--trajectory",
                str(traj_path),
                "--check-dynamics",
            ]
        )
        == 0
    )


def test_real_run_outcome_and_video_metadata(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    out_dir = tmp_path / "meta_out"
    with RealBackend(dry_run=True, calibration_path=cal_file) as backend:
        record, _record_path, _commands_path = run_layout39_on_real_backend(
            backend,
            out_dir=out_dir,
            success=True,
            video_basename="classical_20261130_001.mp4",
            notes=["trial 1 clean grasp"],
        )

    assert record["metrics"]["success"] is True
    assert record["metrics"]["extra"]["video_basename"] == "classical_20261130_001.mp4"
    assert "trial 1 clean grasp" in record["metrics"]["notes"]


def test_dry_run_cli_and_guarded_real_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    out_dir = tmp_path / "cli_out"
    rc = dry_run_main(["--out", str(out_dir), "--calibration", str(cal_file)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry_run: True" in out
    assert "backend: so101_real" in out
    assert "control_hz: 30.0" in out

    rc_no_flag = real_run_main(["--calibration", str(cal_file)])
    assert rc_no_flag == 2
    err = capsys.readouterr().err
    assert "--i-am-at-the-robot" in err

    rc_plan = real_run_main(
        ["--i-am-at-the-robot", "--mode", "plan", "--calibration", str(cal_file)]
    )
    assert rc_plan == 2
    err_plan = capsys.readouterr().err
    assert "unverified" in err_plan


def test_golden_real_home_pose_matches_sourced_lerobot_target() -> None:
    expected_target = {
        "shoulder_pan.pos": -4.0,
        "shoulder_lift.pos": -67.0,
        "elbow_flex.pos": 92.0,
        "wrist_flex.pos": 64.0,
        "wrist_roll.pos": -9.0,
        "gripper.pos": 32.0,
    }
    converted = radians_to_lerobot(real_home_pose_rad())
    for key, expected in expected_target.items():
        assert converted[key] == pytest.approx(expected, abs=1e-9)


def test_live_plan_is_refused_and_home_only_uses_30hz_default(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = FakeSO101Robot()
    with RealBackend(dry_run=False, calibration_path=cal_file, robot=fake) as backend:
        with pytest.raises(RuntimeError, match="unverified"):
            run_layout39_on_real_backend(backend)

    fake_home = FakeSO101Robot()
    fake_home.state["shoulder_pan.pos"] = 0.0
    out_dir = tmp_path / "home_only_out"
    with RealBackend(
        dry_run=True,
        calibration_path=cal_file,
        robot=fake_home,
        max_step_delta_rad=10.0,
    ) as backend:
        record, record_path, commands_path = run_home_only_on_real_backend(
            backend, duration_s=0.2, out_dir=out_dir
        )

    assert DEFAULT_CONTROL_HZ == pytest.approx(30.0)
    assert record["control_hz"] == pytest.approx(30.0)
    extra = record["metrics"]["extra"]
    assert extra["mode"] == "home_only"
    assert record["metrics"]["logged_steps"] == 6
    assert extra["commanded_home_lerobot"]["shoulder_pan.pos"] == pytest.approx(-4.0, abs=1e-6)
    assert extra["readback_lerobot"]["shoulder_pan.pos"] == pytest.approx(0.0, abs=1e-6)

    fake_live = FakeSO101Robot()
    fake_live.state["shoulder_pan.pos"] = 0.0
    with RealBackend(
        dry_run=False,
        calibration_path=cal_file,
        robot=fake_live,
        max_step_delta_rad=10.0,
    ) as live_backend:
        live_record, _, _ = run_home_only_on_real_backend(
            live_backend, duration_s=0.05, settle_s=0.0
        )
    assert live_record["metrics"]["extra"]["readback_lerobot"]["shoulder_pan.pos"] == pytest.approx(
        -4.0, abs=1e-6
    )
    assert record_path is not None and record_path.is_file()
    assert commands_path is not None and commands_path.is_file()


def test_failed_connect_disables_torque_regardless_of_release(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")

    uncal = FakeSO101Robot(calibrated=False)
    backend_uncal = RealBackend(
        dry_run=False,
        calibration_path=cal_file,
        disable_torque_on_disconnect=False,
        robot=uncal,
    )
    with pytest.raises(RuntimeError, match="not calibrated"):
        backend_uncal.connect()
    assert uncal.bus.disable_torque_calls == 1
    assert uncal.bus.torque_enabled is False
    assert uncal.is_connected is False

    failing = FakeSO101Robot(calibrated=True, connect_error=OSError("bus timeout"))
    backend_fail = RealBackend(
        dry_run=False,
        calibration_path=cal_file,
        disable_torque_on_disconnect=False,
        robot=failing,
    )
    with pytest.raises(OSError, match="bus timeout"):
        backend_fail.connect()
    assert failing.bus.disable_torque_calls == 1
    assert failing.bus.torque_enabled is False
    assert failing.is_connected is False


def test_calibration_path_must_match_robot_id_for_lerobot(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "custom_name.json")
    backend = RealBackend(dry_run=False, robot_id="follower", calibration_path=cal_file)
    with pytest.raises(ValueError, match="does not match SO101Follower expected path"):
        backend._build_lerobot_follower()


def test_lerobot_unit_roundtrip_and_move_to_home(tmp_path: Path) -> None:
    targets = {
        "shoulder_pan": math.radians(-4.0),
        "shoulder_lift": math.radians(-67.0),
        "elbow_flex": math.radians(92.0),
        "wrist_flex": math.radians(64.0),
        "wrist_roll": math.radians(-9.0),
        "gripper": 0.32 * GRIPPER_RANGE_RAD,
    }
    roundtrip = lerobot_to_radians(radians_to_lerobot(targets))
    for name in JOINT_NAMES:
        assert roundtrip[name] == pytest.approx(targets[name], abs=1e-9)

    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = FakeSO101Robot()
    fake.state["shoulder_pan.pos"] = 0.0
    with RealBackend(dry_run=True, calibration_path=cal_file, robot=fake) as backend:
        backend.connect()
        backend.move_to_home(duration_s=0.2, hz=20.0)
        assert backend.safety_stats.commands_logged == 4
