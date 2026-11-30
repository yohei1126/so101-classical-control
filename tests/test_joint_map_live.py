"""Headless fake-robot tests for the live joint-map browser script (Issue #42).

``scripts/`` is not a package, so the script is imported by path.  No camera,
HTTP server, or hardware is used: only ``_RobotPoller`` and its cleanup paths
are exercised.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from so101_classical_control.backend import JOINT_NAMES
from so101_classical_control.real.joint_map import validate_joint_map

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "joint_map_live.py"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
OOT_JOINT_MAP_FIXTURE = FIXTURES_DIR / "real_joint_map_out_of_tolerance.json"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("joint_map_live", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


joint_map_live = _load_script()


class _FakeBus:
    def __init__(self) -> None:
        self.torque_enabled = False
        self.disable_torque_calls = 0

    def disable_torque(self) -> None:
        self.disable_torque_calls += 1
        self.torque_enabled = False


class _FakeRobot:
    def __init__(self) -> None:
        self.is_connected = False
        self.is_calibrated = True
        self.bus = _FakeBus()
        self.sent_actions: list[dict[str, float]] = []

    def connect(self, calibrate: bool = True) -> None:
        self.is_connected = True
        # Mimic SO101Follower.connect(calibrate=False) enabling torque via configure().
        self.bus.torque_enabled = True

    def get_observation(self) -> dict[str, float]:
        assert not self.bus.torque_enabled, "torque must be OFF before reading poses"
        return {f"{j}.pos": 0.0 for j in JOINT_NAMES}

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        self.sent_actions.append(dict(action))
        raise AssertionError("so101 joint-map live UI must never send motor commands")

    def disable_torque(self) -> None:
        self.bus.disable_torque()

    def disconnect(self) -> None:
        self.is_connected = False


class _FakeConnectRaisesRobot(_FakeRobot):
    """Enables torque in ``connect()`` (like SO101Follower) and then raises."""

    def connect(self, calibrate: bool = True) -> None:
        self.bus.torque_enabled = True
        self.is_connected = True
        raise OSError("bus timeout during configure()")


def _patch_reader(monkeypatch: pytest.MonkeyPatch, robot: _FakeRobot) -> None:
    monkeypatch.setattr(joint_map_live, "build_lerobot_reader", lambda **_kwargs: robot)


def test_connect_enables_torque_then_raises_leaves_torque_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeConnectRaisesRobot()
    _patch_reader(monkeypatch, fake)

    with pytest.raises(OSError, match="bus timeout"):
        joint_map_live._RobotPoller("dummy-port", "follower", Path("follower.json"))

    assert fake.bus.disable_torque_calls >= 1
    assert fake.bus.torque_enabled is False
    assert fake.is_connected is False
    assert fake.sent_actions == []


def test_normal_close_disables_torque_and_disconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeRobot()
    _patch_reader(monkeypatch, fake)

    poller = joint_map_live._RobotPoller("dummy-port", "follower", Path("follower.json"))
    assert fake.bus.torque_enabled is False

    poller.close()

    assert fake.bus.disable_torque_calls >= 1
    assert fake.bus.torque_enabled is False
    assert fake.is_connected is False
    assert poller.running is False
    assert poller._thread.is_alive() is False
    assert fake.sent_actions == []


def test_handler_sampling_never_sends_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeRobot()
    _patch_reader(monkeypatch, fake)

    poller = joint_map_live._RobotPoller("dummy-port", "follower", Path("follower.json"))
    try:
        reading = poller.sample_mean(samples=2)
    finally:
        poller.close()

    assert set(reading) == {f"{j}.pos" for j in JOINT_NAMES}
    assert fake.sent_actions == []
    assert fake.bus.torque_enabled is False


def _out_of_tolerance_samples() -> dict[str, Any]:
    poses = json.loads(OOT_JOINT_MAP_FIXTURE.read_text(encoding="utf-8"))["poses_used"]
    return {p["name"]: p for p in poses}


def test_fit_helper_persists_out_of_tolerance_map(tmp_path: Path) -> None:
    samples = _out_of_tolerance_samples()

    jmap, out_path = joint_map_live.fit_and_persist_joint_map(
        samples,
        out_dir=tmp_path,
        robot_id="follower",
        calibration_path=None,
    )

    assert out_path.is_file()
    assert jmap["residuals"]["within_tolerance"] is False
    # The write path does not gate on tolerance: the file is on disk.
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["residuals"]["within_tolerance"] is False

    msg = joint_map_live.format_fit_message(jmap, out_path)
    assert "PASS" not in msg
    assert "within_tolerance=False" in msg
    assert "max_abs_residual_rad=" in msg

    # The strict plan gate still refuses the persisted out-of-tolerance map.
    with pytest.raises(ValueError, match="exceeds tolerance"):
        validate_joint_map(written)


def test_parse_pose_index_accepts_only_valid_integer_in_range() -> None:
    assert joint_map_live._parse_pose_index("0") == 0
    assert joint_map_live._parse_pose_index("6") == 6

    for bad in (None, "", "abc", "1.5", "-1", "7", "100"):
        with pytest.raises(ValueError):
            joint_map_live._parse_pose_index(bad)


def test_invalid_pose_index_raises_without_index_error() -> None:
    # A clear ValueError (turned into 4xx by the handler) rather than IndexError.
    with pytest.raises(ValueError, match="out of range"):
        joint_map_live._parse_pose_index("7")
    with pytest.raises(ValueError, match="must be an integer"):
        joint_map_live._parse_pose_index("nope")


def test_sample_backup_roundtrips_through_restore_loader(tmp_path: Path) -> None:
    samples = _out_of_tolerance_samples()
    backup = joint_map_live.write_sampled_poses_backup(samples, tmp_path)

    assert backup == joint_map_live.sampled_poses_backup_path(tmp_path)
    assert backup.name == joint_map_live.SAMPLED_POSES_FILENAME
    assert backup.is_file()

    restored = joint_map_live.load_sampled_poses(backup)
    assert restored == samples
    expected = {p.name for p in joint_map_live.DEFAULT_REFERENCE_POSES if p.name in samples}
    assert set(restored) == expected
