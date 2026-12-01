"""Unit tests for the macOS CGL software-renderer fallback."""

from __future__ import annotations

import platform
from types import SimpleNamespace

import pytest

from so101_classical_control.sim import gl_fallback


def test_install_cgl_software_fallback_noop_on_non_darwin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    called = False

    def fail_if_imported(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("should not import mujoco.cgl on Linux")

    monkeypatch.setitem(__import__("sys").modules, "mujoco.cgl", SimpleNamespace())
    monkeypatch.setattr(gl_fallback, "_PATCH_ATTR", "_test_unused")
    gl_fallback.install_cgl_software_fallback()
    assert not called


def test_install_cgl_software_fallback_noop_when_non_cgl_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setenv("MUJOCO_GL", "glfw")
    gl_fallback.install_cgl_software_fallback()


def test_install_cgl_software_fallback_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if platform.system() != "Darwin":
        pytest.skip("CGL fallback only patches GLContext on macOS")

    import mujoco.cgl as mujoco_cgl

    gl_fallback.install_cgl_software_fallback()
    first_init = mujoco_cgl.GLContext.__init__
    gl_fallback.install_cgl_software_fallback()
    assert mujoco_cgl.GLContext.__init__ is first_init
    assert getattr(first_init, gl_fallback._PATCH_ATTR, False) is True


def test_install_cgl_software_fallback_reraises_other_cgl_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if platform.system() != "Darwin":
        pytest.skip("CGL fallback only applies on macOS")

    from mujoco.cgl import cgl

    class DummyGLContext:
        def __init__(self, max_width: int, max_height: int) -> None:
            del max_width, max_height
            raise cgl.CGLError("invalid context")

    monkeypatch.setattr("mujoco.cgl.GLContext", DummyGLContext)
    gl_fallback.install_cgl_software_fallback()

    with pytest.raises(cgl.CGLError, match="invalid context"):
        DummyGLContext(64, 64)
