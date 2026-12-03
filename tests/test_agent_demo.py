"""Tests for the offline demo and the no-network guarantee (Issue #54).

The demo is scripted: StubLLM, FakeSkillExecutor, and synthetic frames. It must
write ``trial.json`` and a ``trial.gif`` that animate one failure then one
retry. A separate test installs a socket/urllib tripwire and proves that running
the whole loop plus the demo never opens a connection.
"""

from __future__ import annotations

import json
import socket
import urllib.request
from pathlib import Path

import pytest

from so101_classical_control.agent import demo


def test_demo_writes_trial_and_gif(tmp_path: Path) -> None:
    trial_path, gif_path = demo.run_demo(tmp_path)
    assert trial_path == tmp_path / "trial.json"
    assert gif_path == tmp_path / "trial.gif"
    assert trial_path.is_file()
    assert gif_path.is_file()

    trial = json.loads(trial_path.read_text(encoding="utf-8"))
    assert trial["retry_ran"] is True
    assert trial["final_success"] is True
    assert len(trial["attempts"]) == 2
    assert trial["attempts"][0]["judge"]["success"] is False
    assert trial["attempts"][1]["judge"]["success"] is True
    # The retry is the one retry, not a third attempt.
    assert trial["attempts"][1]["retry"] is True


def test_demo_gif_has_multiple_frames(tmp_path: Path) -> None:
    from PIL import Image

    _, gif_path = demo.run_demo(tmp_path)
    with Image.open(gif_path) as image:
        frames = getattr(image, "n_frames", 1)
        assert frames >= 4  # plan + verdict for each of two attempts
        assert image.format == "GIF"


def test_demo_cli_runs(tmp_path: Path) -> None:
    assert demo.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / "trial.json").is_file()
    assert (tmp_path / "trial.gif").is_file()


def test_demo_cli_help() -> None:
    with pytest.raises(SystemExit) as raised:
        demo.main(["--help"])
    assert raised.value.code == 0


def test_no_network_is_touched_by_loop_or_demo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Install a socket and urllib tripwire; the loop and demo must not trip it."""

    def _fail(*args, **kwargs):  # noqa: ANN001, ANN002
        raise AssertionError(f"network access attempted: args={args!r}")

    monkeypatch.setattr(socket.socket, "connect", _fail)
    monkeypatch.setattr(socket, "create_connection", _fail)
    monkeypatch.setattr(urllib.request, "urlopen", _fail)

    demo.run_demo(tmp_path)
    assert (tmp_path / "trial.json").is_file()
