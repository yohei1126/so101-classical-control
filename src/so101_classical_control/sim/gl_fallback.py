"""macOS CGL software-renderer fallback for sandboxed headless MuJoCo rendering."""

from __future__ import annotations

import ctypes
import os
import platform
from typing import Any

_CGL_ENV_VALUES = ("", "cgl", "enable", "enabled", "on", "true", "1")
_PATCH_ATTR = "_so101_cgl_fallback_installed"


def _software_pixel_format_candidates(cgl_mod: Any) -> tuple[tuple[int, ...], ...]:
    """Return CGL pixel-format attribute lists without ``CGLPFAAccelerated``."""
    attrib = cgl_mod.CGLPixelFormatAttribute
    profile = cgl_mod.CGLOpenGLProfile
    base = (
        attrib.CGLPFAOpenGLProfile,
        profile.CGLOGLPVersion_Legacy,
        attrib.CGLPFAColorSize,
        24,
        attrib.CGLPFAAlphaSize,
        8,
        attrib.CGLPFADepthSize,
        24,
        attrib.CGLPFAStencilSize,
        8,
    )
    multisample = (
        *base,
        attrib.CGLPFAMultisample,
        attrib.CGLPFASampleBuffers,
        1,
        attrib.CGLPFASample,
        4,
        0,
    )
    return (multisample, (*base, 0))


def _init_software_cgl_context(gl_ctx: Any, cgl_mod: Any) -> None:
    """Initialize a ``mujoco.cgl.GLContext`` using the macOS software renderer."""
    last_error: Exception | None = None
    for attrib_values in _software_pixel_format_candidates(cgl_mod):
        attribs = (ctypes.c_int * len(attrib_values))(*attrib_values)
        pix = cgl_mod.CGLPixelFormatObj()
        npix = cgl_mod.GLint()
        try:
            cgl_mod.CGLChoosePixelFormat(attribs, ctypes.byref(pix), ctypes.byref(npix))
        except cgl_mod.CGLError as exc:
            last_error = exc
            continue
        context = cgl_mod.CGLContextObj()
        cgl_mod.CGLCreateContext(pix, 0, ctypes.byref(context))
        gl_ctx._pix = pix
        gl_ctx._context = context
        return

    assert last_error is not None
    raise last_error


def install_cgl_software_fallback() -> None:
    """Patch ``mujoco.cgl.GLContext`` to fall back to software CGL on pixel-format failure.

    Inside restricted macOS sandboxes, ``CGLChoosePixelFormat`` with
    ``CGLPFAAccelerated`` fails with ``CGLError: invalid pixel format``.
    This wrapper preserves the hardware-accelerated path when available and
    retries without ``CGLPFAAccelerated`` only when that error occurs.
    No-op on non-macOS platforms or when ``MUJOCO_GL`` selects another backend.
    """
    if platform.system() != "Darwin":
        return
    mujoco_gl = os.environ.get("MUJOCO_GL", "").lower().strip()
    if mujoco_gl not in _CGL_ENV_VALUES:
        return

    try:
        import mujoco.cgl as mujoco_cgl
        from mujoco.cgl import cgl
    except Exception:
        return

    gl_context_cls = getattr(mujoco_cgl, "GLContext", None)
    if gl_context_cls is None:
        return

    orig_init = gl_context_cls.__init__
    if getattr(orig_init, _PATCH_ATTR, False):
        return

    def _init_with_software_fallback(self: Any, max_width: int, max_height: int) -> None:
        try:
            orig_init(self, max_width, max_height)
        except cgl.CGLError as exc:
            if "invalid pixel format" not in str(exc).lower():
                raise
            _init_software_cgl_context(self, cgl)

    setattr(_init_with_software_fallback, _PATCH_ATTR, True)
    gl_context_cls.__init__ = _init_with_software_fallback
