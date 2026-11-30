"""Headless fake-robot tests for the live joint-map browser script (Issue #42).

``scripts/`` is not a package, so the script is imported by path.  No camera,
HTTP server, or hardware is used: only ``_RobotPoller`` and its cleanup paths
are exercised.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from so101_classical_control.backend import JOINT_NAMES

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "joint_map_live.py"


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
