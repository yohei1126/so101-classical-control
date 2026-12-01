"""Pytest configuration for SO-101 classical control tests."""

from __future__ import annotations

import pytest

from so101_classical_control.sim.gl_fallback import install_cgl_software_fallback


def pytest_configure(config: pytest.Config) -> None:
    """Install macOS software CGL fallback when hardware acceleration is blocked."""
    del config
    install_cgl_software_fallback()
