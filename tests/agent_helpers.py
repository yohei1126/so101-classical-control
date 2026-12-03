"""Shared helpers for the Issue #54 agent tests.

All tests here are offline, deterministic, and headless. Any scenario can build
an executor, planner, and judge from the committed fixtures under
``tests/fixtures/agent/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "agent"
SCENARIOS_PATH = FIXTURES / "scenarios.json"
FRAMES = FIXTURES / "frames"


def load_scenarios() -> dict[str, Any]:
    """Load the committed scenario fixture mapping."""
    return json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))["scenarios"]


def load_frame(name: str) -> np.ndarray:
    """Load a committed fixture PNG as an RGB ``uint8`` array via Pillow."""
    from PIL import Image

    with Image.open(FRAMES / name) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def fixture_images() -> dict[str, np.ndarray]:
    """Return the ``top_cam``/``wrist_cam`` fixture images keyed by camera."""
    return {
        "top_cam": load_frame("top_cam_off_paper.png"),
        "wrist_cam": load_frame("wrist_cam.png"),
    }
