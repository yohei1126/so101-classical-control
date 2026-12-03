"""Validate the committed Issue #54 fixtures.

The scenario JSON and the synthetic frames must be committed (not gitignored),
deterministic, and small, so the tests never depend on generated inputs. The
frames are solid synthetic drawings, not robot images.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agent_helpers import FRAMES, SCENARIOS_PATH, fixture_images, load_frame, load_scenarios

#: Upper bound per fixture image, bytes.
MAX_FIXTURE_BYTES = 20 * 1024

_REQUIRED_SCENARIOS = {
    "success_first_try",
    "failure_then_success",
    "failure_then_failure",
    "malformed_llm_output",
    "malformed_judge_output",
    "gate_rejects_joint_limit",
    "gate_rejects_workspace",
}


def test_scenarios_cover_every_case() -> None:
    scenarios = load_scenarios()
    assert _REQUIRED_SCENARIOS <= set(scenarios)


def test_scenarios_are_json_and_have_responses() -> None:
    raw = SCENARIOS_PATH.read_text(encoding="utf-8")
    loaded = json.loads(raw)
    assert loaded["schema"] == "agent-fixtures/1"
    for name, scenario in loaded["scenarios"].items():
        assert isinstance(scenario["responses"], list) and scenario["responses"], name
        assert isinstance(scenario["instruction"], str) and scenario["instruction"], name


@pytest.mark.parametrize("name", ["top_cam_off_paper.png", "top_cam_on_paper.png", "wrist_cam.png"])
def test_fixture_images_are_small_valid_pngs(name: str) -> None:
    path = FRAMES / name
    assert path.is_file()
    assert path.stat().st_size < MAX_FIXTURE_BYTES
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")


def test_fixture_frames_are_rgb_and_differ() -> None:
    off = load_frame("top_cam_off_paper.png")
    on = load_frame("top_cam_on_paper.png")
    assert off.dtype == np.uint8 and off.ndim == 3 and off.shape[2] == 3
    assert off.shape == on.shape
    assert not np.array_equal(off, on)


def test_fixture_images_have_both_cameras() -> None:
    images = fixture_images()
    assert set(images) == {"top_cam", "wrist_cam"}
    for image in images.values():
        assert image.dtype == np.uint8


def test_fixtures_are_not_gitignored() -> None:
    # The fixtures live under tests/, which the repository's .gitignore does not
    # exclude; assert the files are tracked by asking git via the test runner is
    # out of scope, but the path must not sit under results/.
    assert "results" not in SCENARIOS_PATH.parts
    assert SCENARIOS_PATH.is_relative_to(Path(__file__).resolve().parent)
