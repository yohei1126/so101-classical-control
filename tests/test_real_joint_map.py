"""Unit tests for so101-real-joint-map fitting, validation, and --mode plan gating (Issue #42)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from so101_classical_control.backend import JOINT_NAMES
from so101_classical_control.eval.conditions import load_conditions, lookup
from so101_classical_control.real import RealBackend
from so101_classical_control.real.backend import GRIPPER_RANGE_RAD, real_home_pose_rad
from so101_classical_control.real.cli import real_run_main, run_layout39_on_real_backend
from so101_classical_control.real.joint_map import (
    DEFAULT_REFERENCE_POSES,
    JOINT_MAP_SCHEMA_VERSION,
    MAX_JOINT_MAP_RESIDUAL_RAD,
    collect_pose_readings,
    evaluate_joint_map_residuals,
    fit_joint_map,
    joint_map_main,
    lerobot_to_mjcf,
    load_and_validate_joint_map,
    mjcf_to_lerobot,
    validate_joint_map,
    validate_joint_map_for_hardware,
    write_joint_map,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SYNTHETIC_POSES_FIXTURE = FIXTURES_DIR / "real_joint_map_poses_synthetic.json"
VALID_JOINT_MAP_FIXTURE = FIXTURES_DIR / "real_joint_map_valid.json"
OOT_JOINT_MAP_FIXTURE = FIXTURES_DIR / "real_joint_map_out_of_tolerance.json"


class _FakeBus:
    def __init__(self) -> None:
        self.torque_enabled = False
        self.disable_torque_calls = 0

    def disable_torque(self) -> None:
        self.disable_torque_calls += 1
        self.torque_enabled = False


class _FakeReaderRobot:
    def __init__(self, observations: list[dict[str, float]]) -> None:
        self.is_connected = False
        self.is_calibrated = True
        self.bus = _FakeBus()
        self.sent_actions: list[dict[str, float]] = []
        self._observations = list(observations)
        self._idx = 0

    def connect(self, calibrate: bool = True) -> None:
        self.is_connected = True
        # Mimic SO101Follower.connect(calibrate=False) enabling torque via configure().
        self.bus.torque_enabled = True

    def get_observation(self) -> dict[str, Any]:
        assert not self.bus.torque_enabled, "torque must be OFF before reading poses"
        obs = self._observations[min(self._idx, len(self._observations) - 1)]
        self._idx += 1
        return dict(obs)

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("so101-real-joint-map must never send motor commands")

    def disconnect(self) -> None:
        self.is_connected = False


class _FakeConnectRaisesRobot(_FakeReaderRobot):
    """Enables torque in ``connect()`` (like SO101Follower) and then raises."""

    def connect(self, calibrate: bool = True) -> None:
        self.bus.torque_enabled = True
        self.is_connected = True
        raise OSError("bus timeout during configure()")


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


def test_fit_recovers_known_sign_offset_and_scale(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    poses = json.loads(SYNTHETIC_POSES_FIXTURE.read_text(encoding="utf-8"))

    jm = fit_joint_map(
        poses,
        robot_id="follower",
        calibration_path=cal_file,
        date_utc="2026-11-30T00:00:00Z",
    )
    validate_joint_map(jm)

    assert jm["schema_version"] == JOINT_MAP_SCHEMA_VERSION
    assert jm["robot_calibration_id"].startswith("follower:")

    expected_signs = {
        "shoulder_pan": 1,
        "shoulder_lift": -1,
        "elbow_flex": 1,
        "wrist_flex": 1,
        "wrist_roll": -1,
        "gripper": 1,
    }
    expected_offsets = {
        "shoulder_pan": math.radians(5.0),
        "shoulder_lift": math.radians(10.0),
        "elbow_flex": math.radians(-3.0),
        "wrist_flex": math.radians(8.0),
        "wrist_roll": math.radians(12.0),
    }

    for name, sign in expected_signs.items():
        entry = jm["joints"][name]
        assert entry["sign"] == sign
        assert entry["scale_check_passed"] is True
        if name != "gripper":
            assert entry["scale_ratio"] == pytest.approx(1.0, abs=1e-6)
            assert entry["offset_rad"] == pytest.approx(expected_offsets[name], abs=1e-6)
            assert entry["max_abs_residual_rad"] == pytest.approx(0.0, abs=1e-9)
        else:
            assert entry["scale_ratio"] == pytest.approx(100.0 / 96.0, abs=1e-6)

    grip = jm["joints"]["gripper"]
    assert grip["closed_reading"] == pytest.approx(2.0)
    assert grip["open_reading"] == pytest.approx(98.0)
    assert grip["mjcf_range_rad"] == [0.0, GRIPPER_RANGE_RAD]

    # Roundtrip mjcf <-> lerobot using fitted map.
    mjcf_sample = {j: 0.25 for j in JOINT_NAMES}
    converted = lerobot_to_mjcf(mjcf_to_lerobot(mjcf_sample, jm), jm)
    for j in JOINT_NAMES:
        assert converted[j] == pytest.approx(mjcf_sample[j], abs=1e-9)


def test_flipped_sign_is_detected() -> None:
    poses = json.loads(SYNTHETIC_POSES_FIXTURE.read_text(encoding="utf-8"))
    jm = load_and_validate_joint_map(VALID_JOINT_MAP_FIXTURE)

    # 1. Fit automatically detects negative sign on shoulder_lift and wrist_roll.
    assert jm["joints"]["shoulder_lift"]["sign"] == -1
    assert jm["joints"]["wrist_roll"]["sign"] == -1

    # 2. Flipping a joint's sign in the map produces large residuals > tolerance.
    flipped = json.loads(json.dumps(jm))
    flipped["joints"]["shoulder_pan"]["sign"] = -1
    per_joint = evaluate_joint_map_residuals(flipped, poses)
    assert per_joint["shoulder_pan"] > MAX_JOINT_MAP_RESIDUAL_RAD


def test_collect_pose_readings_disables_torque_and_never_sends_commands() -> None:
    poses = json.loads(SYNTHETIC_POSES_FIXTURE.read_text(encoding="utf-8"))
    fake = _FakeReaderRobot([p["lerobot_reading"] for p in poses])

    captured = collect_pose_readings(
        fake,
        DEFAULT_REFERENCE_POSES,
        samples=1,
        prompt_fn=lambda _msg: "",
    )
    assert len(captured) == len(DEFAULT_REFERENCE_POSES)
    assert fake.bus.disable_torque_calls >= 2
    assert fake.bus.torque_enabled is False
    assert fake.is_connected is False
    assert fake.sent_actions == []


def test_collect_pose_readings_disables_torque_when_connect_raises() -> None:
    fake = _FakeConnectRaisesRobot([])

    with pytest.raises(OSError, match="bus timeout"):
        collect_pose_readings(fake, DEFAULT_REFERENCE_POSES, samples=1, prompt_fn=lambda _msg: "")

    # connect() enabled torque, then raised; the finally path must disable it again.
    assert fake.bus.disable_torque_calls >= 1
    assert fake.bus.torque_enabled is False
    assert fake.is_connected is False
    assert fake.sent_actions == []


def test_joint_map_cli_from_poses_and_dry_run(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    out_file = tmp_path / "jm_from_poses.json"
    rc = joint_map_main(
        [
            "--from-poses",
            str(SYNTHETIC_POSES_FIXTURE),
            "--calibration",
            str(cal_file),
            "--out-file",
            str(out_file),
        ]
    )
    assert rc == 0
    loaded = load_and_validate_joint_map(out_file)
    assert loaded["schema_version"] == JOINT_MAP_SCHEMA_VERSION

    dry_dir = tmp_path / "real_joint_map"
    rc_dry = joint_map_main(
        [
            "--dry-run",
            "--calibration",
            str(cal_file),
            "--out",
            str(dry_dir),
        ]
    )
    assert rc_dry == 0
    written = list(dry_dir.glob("joint_map_follower_*.json"))
    assert len(written) == 1
    load_and_validate_joint_map(written[0])


def test_dry_run_map_is_refused_on_live_hardware(tmp_path: Path) -> None:
    # The calibration file exists so the pre-fix code would bind a matching SHA
    # to the synthetic identity dry-run poses and pass the hardware gate.
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    out_file = tmp_path / "dry_run_map.json"
    rc = joint_map_main(
        [
            "--dry-run",
            "--calibration",
            str(cal_file),
            "--out-file",
            str(out_file),
        ]
    )
    assert rc == 0

    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["calibration_sha256"] is None
    assert written["dry_run"] is True
    # The synthetic map still passes structural / residual validation.
    load_and_validate_joint_map(out_file)

    with pytest.raises(ValueError, match="dry_run"):
        validate_joint_map_for_hardware(
            out_file, robot_id="follower", calibration_path=cal_file
        )

    with pytest.raises(ValueError, match="dry_run"):
        RealBackend(
            dry_run=False,
            mode="plan",
            joint_map_path=out_file,
            calibration_path=cal_file,
            robot=_FakeReaderRobot([]),
        )


def test_plan_mode_refuses_missing_invalid_or_out_of_tolerance_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = _FakeReaderRobot(
        [json.loads(SYNTHETIC_POSES_FIXTURE.read_text(encoding="utf-8"))[0]["lerobot_reading"]]
    )

    # Missing joint_map_path in RealBackend(mode="plan", dry_run=False)
    with pytest.raises(ValueError, match="joint_map_path"):
        RealBackend(dry_run=False, mode="plan", calibration_path=cal_file, robot=fake)

    # Out-of-tolerance fixture
    with pytest.raises(ValueError, match="exceeds tolerance"):
        RealBackend(
            dry_run=False,
            mode="plan",
            joint_map_path=OOT_JOINT_MAP_FIXTURE,
            calibration_path=cal_file,
            robot=fake,
        )

    # Wrong schema version
    bad_schema = tmp_path / "bad_schema.json"
    bad_payload = json.loads(VALID_JOINT_MAP_FIXTURE.read_text(encoding="utf-8"))
    bad_payload["schema_version"] = "wrong/0"
    bad_schema.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        RealBackend(
            dry_run=False,
            mode="plan",
            joint_map_path=bad_schema,
            calibration_path=cal_file,
            robot=fake,
        )

    # CLI refuses missing --joint-map and out-of-tolerance --joint-map
    rc_missing = real_run_main(
        ["--i-am-at-the-robot", "--mode", "plan", "--calibration", str(cal_file)]
    )
    assert rc_missing == 2
    assert "unverified" in capsys.readouterr().err

    rc_oot = real_run_main(
        [
            "--i-am-at-the-robot",
            "--mode",
            "plan",
            "--joint-map",
            str(OOT_JOINT_MAP_FIXTURE),
            "--calibration",
            str(cal_file),
        ]
    )
    assert rc_oot == 2
    assert "exceeds tolerance" in capsys.readouterr().err


def test_plan_mode_refuses_map_not_bound_to_active_calibration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = _FakeReaderRobot(
        [json.loads(SYNTHETIC_POSES_FIXTURE.read_text(encoding="utf-8"))[0]["lerobot_reading"]]
    )
    base = json.loads(VALID_JOINT_MAP_FIXTURE.read_text(encoding="utf-8"))

    # Null SHA (as a --dry-run map would carry) is never usable on live hardware.
    null_sha = json.loads(json.dumps(base))
    null_sha["calibration_sha256"] = None
    null_path = tmp_path / "null_sha.json"
    null_path.write_text(json.dumps(null_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="calibration_sha256 is null"):
        validate_joint_map_for_hardware(
            null_path, robot_id="follower", calibration_path=cal_file
        )
    with pytest.raises(ValueError, match="calibration_sha256 is null"):
        RealBackend(
            dry_run=False,
            mode="plan",
            joint_map_path=null_path,
            calibration_path=cal_file,
            robot=fake,
        )

    # Different SHA.
    wrong_sha = json.loads(json.dumps(base))
    wrong_sha["calibration_sha256"] = "0" * 64
    wrong_sha_path = tmp_path / "wrong_sha.json"
    wrong_sha_path.write_text(json.dumps(wrong_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        validate_joint_map_for_hardware(
            wrong_sha_path, robot_id="follower", calibration_path=cal_file
        )
    with pytest.raises(ValueError, match="does not match"):
        RealBackend(
            dry_run=False,
            mode="plan",
            joint_map_path=wrong_sha_path,
            calibration_path=cal_file,
            robot=fake,
        )

    # Different robot_id.
    wrong_robot = json.loads(json.dumps(base))
    wrong_robot["robot_id"] = "leader"
    wrong_robot_path = tmp_path / "wrong_robot.json"
    wrong_robot_path.write_text(json.dumps(wrong_robot), encoding="utf-8")
    with pytest.raises(ValueError, match="robot_id"):
        validate_joint_map_for_hardware(
            wrong_robot_path, robot_id="follower", calibration_path=cal_file
        )

    # CLI refuses a mismatched map too.
    rc = real_run_main(
        [
            "--i-am-at-the-robot",
            "--mode",
            "plan",
            "--joint-map",
            str(null_path),
            "--calibration",
            str(cal_file),
        ]
    )
    assert rc == 2
    assert "calibration_sha256 is null" in capsys.readouterr().err


def test_validate_recomputes_residuals_and_refuses_edited_map() -> None:
    poses = json.loads(SYNTHETIC_POSES_FIXTURE.read_text(encoding="utf-8"))
    valid = json.loads(VALID_JOINT_MAP_FIXTURE.read_text(encoding="utf-8"))

    # Break shoulder_pan's sign, then doctor the stored residuals to look in-tolerance.
    tampered = json.loads(json.dumps(valid))
    tampered["joints"]["shoulder_pan"]["sign"] = -1
    tampered["joints"]["shoulder_pan"]["max_abs_residual_rad"] = 0.0
    tampered["residuals"]["max_abs_residual_rad"] = 0.0
    tampered["residuals"]["per_joint_max_abs_rad"]["shoulder_pan"] = 0.0
    tampered["residuals"]["within_tolerance"] = True

    recomputed = evaluate_joint_map_residuals(tampered, poses)
    assert recomputed["shoulder_pan"] > MAX_JOINT_MAP_RESIDUAL_RAD
    with pytest.raises(ValueError, match="exceeds tolerance"):
        validate_joint_map(tampered)

    # A wrong offset with doctored residuals is refused as well.
    offset = json.loads(json.dumps(valid))
    offset["joints"]["elbow_flex"]["offset_rad"] += math.radians(20.0)
    offset["joints"]["elbow_flex"]["max_abs_residual_rad"] = 0.0
    offset["residuals"]["max_abs_residual_rad"] = 0.0
    offset["residuals"]["per_joint_max_abs_rad"]["elbow_flex"] = 0.0
    offset["residuals"]["within_tolerance"] = True
    with pytest.raises(ValueError, match="exceeds tolerance"):
        validate_joint_map(offset)


def test_write_joint_map_persists_out_of_tolerance_map(tmp_path: Path) -> None:
    oot = json.loads(OOT_JOINT_MAP_FIXTURE.read_text(encoding="utf-8"))
    out = tmp_path / "oot_written.json"
    write_joint_map(oot, out)
    assert out.is_file()
    # Persisted, but the strict plan gate still refuses it.
    with pytest.raises(ValueError, match="exceeds tolerance"):
        validate_joint_map(json.loads(out.read_text(encoding="utf-8")))


def test_plan_mode_succeeds_with_valid_joint_map(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    home_reading = json.loads(SYNTHETIC_POSES_FIXTURE.read_text(encoding="utf-8"))[0][
        "lerobot_reading"
    ]

    class _FakeLivePlanRobot(_FakeReaderRobot):
        def get_observation(self) -> dict[str, Any]:
            return dict(self._observations[min(self._idx, len(self._observations) - 1)])

        def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
            sent = {k: float(v) for k, v in action.items()}
            self.sent_actions.append(sent)
            self._observations = [sent]
            self._idx = 0
            return sent

    fake = _FakeLivePlanRobot([home_reading])
    out_dir = tmp_path / "plan_out"
    with RealBackend(
        dry_run=False,
        mode="plan",
        joint_map_path=VALID_JOINT_MAP_FIXTURE,
        calibration_path=cal_file,
        robot=fake,
        max_step_delta_rad=10.0,
    ) as backend:
        backend.connect()
        # At synthetic mjcf_home reading, lerobot_to_mjcf maps arm joints to 0.0 rad
        # and gripper within residual tolerance of 0.0 rad.
        pos = backend.read_joint_positions()
        for name in JOINT_NAMES:
            tol = 0.05 if name == "gripper" else 1e-6
            assert pos[name] == pytest.approx(0.0, abs=tol)

        record, record_path, commands_path = run_layout39_on_real_backend(
            backend, dt_s=0.2, settle_s=0.0, out_dir=out_dir
        )

    assert record["metrics"]["extra"]["dry_run"] is False
    assert len(fake.sent_actions) > 0
    assert record_path is not None and record_path.is_file()
    assert commands_path is not None and commands_path.is_file()


def test_plan_move_to_home_uses_mapped_mjcf_frame(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    conditions = load_conditions()
    recorded_home = lookup(conditions, "initial_pose.real_commanded_home.values")
    jm = load_and_validate_joint_map(VALID_JOINT_MAP_FIXTURE)

    class _FakeLivePlanRobot(_FakeReaderRobot):
        def get_observation(self) -> dict[str, Any]:
            return dict(self._observations[min(self._idx, len(self._observations) - 1)])

        def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
            sent = {k: float(v) for k, v in action.items()}
            self.sent_actions.append(sent)
            self._observations = [sent]
            self._idx = 0
            return sent

    fake = _FakeLivePlanRobot([recorded_home])
    with RealBackend(
        dry_run=False,
        mode="plan",
        joint_map_path=VALID_JOINT_MAP_FIXTURE,
        calibration_path=cal_file,
        robot=fake,
        max_step_delta_rad=10.0,
    ) as backend:
        backend.connect()
        # home_pose is expressed in the mapped MJCF frame, not naive degree->radian.
        expected_mjcf_home = lerobot_to_mjcf(recorded_home, jm)
        for name in JOINT_NAMES:
            assert backend.home_pose()[name] == pytest.approx(expected_mjcf_home[name], abs=1e-9)

        # Mapping home back to LeRobot units recovers the sourced recording home.
        mapped_back = mjcf_to_lerobot(backend.home_pose(), jm)
        for name in JOINT_NAMES:
            assert mapped_back[f"{name}.pos"] == pytest.approx(
                float(recorded_home[name]), abs=1e-6
            )

        # move_to_home's final commanded MJCF target maps back to the recording home.
        backend.move_to_home(duration_s=0.2, hz=10.0)
        last = backend.command_log[-1].safe_targets_rad
        mapped_last = mjcf_to_lerobot(last, jm)
        for name in JOINT_NAMES:
            assert mapped_last[f"{name}.pos"] == pytest.approx(
                float(recorded_home[name]), abs=1e-3
            )


def test_home_only_without_joint_map_stays_naive_lerobot(tmp_path: Path) -> None:
    cal_file = _write_fake_calibration(tmp_path / "follower.json")
    fake = _FakeReaderRobot([])
    with RealBackend(dry_run=True, calibration_path=cal_file, robot=fake) as backend:
        for name in JOINT_NAMES:
            assert backend.home_pose()[name] == pytest.approx(
                real_home_pose_rad()[name], abs=1e-12
            )
