"""LLM adapters: a scripted stub for CI and a guarded Gemini REST client.

:class:`StubLLM` returns pre-scripted text and records every call, so tests and
the offline demo are deterministic and make no network access.

:class:`GeminiClient` is the pluggable real adapter. It uses only the standard
library (``urllib``) against the Gemini REST API, reads the key from
``GEMINI_API_KEY``, and takes the model name as a parameter. It is **disabled by
default**: constructing it without ``allow_network=True`` raises, and calling it
without a key raises. The transport is injectable (``opener``) so tests can
verify the request shape without opening a socket. CI never constructs it with
network enabled and never calls it.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

#: Default Gemini model used when the caller does not pass one.
DEFAULT_GEMINI_MODEL: Final[str] = "gemini-2.0-flash"
#: Environment variable the API key is read from.
GEMINI_API_KEY_ENV: Final[str] = "GEMINI_API_KEY"
#: Gemini REST endpoint template.
GEMINI_ENDPOINT: Final[str] = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class StubLLM:
    """A scripted :class:`~.interfaces.LLMClient` for tests and the demo.

    ``responses`` is consumed in order; each call returns the next string and
    records ``(prompt, sorted image keys)``. Running out of scripted responses
    is an error, so a test never silently gets a default answer.
    """

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        prompt: str,
        images: Mapping[str, np.ndarray] | None = None,
    ) -> str:
        """Return the next scripted response and record the call."""
        image_keys = tuple(sorted((images or {}).keys()))
        self.calls.append({"prompt": prompt, "image_keys": image_keys})
        if self._index >= len(self._responses):
            raise RuntimeError("StubLLM ran out of scripted responses")
        response = self._responses[self._index]
        self._index += 1
        return response

    @property
    def remaining(self) -> int:
        """Number of scripted responses not yet returned."""
        return len(self._responses) - self._index


# ---------------------------------------------------------------------------
# Minimal stdlib PNG encoder (no Pillow, keeps the adapter stdlib-only)
# ---------------------------------------------------------------------------


def _png_bytes(image: np.ndarray) -> bytes:
    """Encode an RGB ``uint8`` array as a PNG byte string using only stdlib."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"image must be HxWx3 or HxWx4, got shape {array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    height, width, channels = array.shape
    color_type = 2 if channels == 3 else 6
    raw = bytearray()
    for row in array:
        raw.append(0)  # PNG filter type 0: none
        raw.extend(row.tobytes())

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# Gemini REST client
# ---------------------------------------------------------------------------


@dataclass
class _TransportResponse:
    """Minimal response object the injected opener must return."""

    payload: bytes

    def read(self) -> bytes:
        """Return the response body bytes."""
        return self.payload


def _urllib_opener(request: Any) -> _TransportResponse:  # pragma: no cover - real network
    """Default transport: perform the request with ``urllib`` and read the body."""
    import urllib.request

    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - opt-in only
        return _TransportResponse(response.read())


@dataclass
class GeminiClient:
    """Opt-in Gemini REST adapter built on the standard library.

    Attributes
    ----------
    model
        Gemini model name.
    allow_network
        Must be ``True`` to construct. Defaults to ``False`` and then raises, so
        no code path reaches the network by accident.
    opener
        Transport callable taking a ``urllib.request.Request`` and returning an
        object with ``read() -> bytes``. Tests inject a fake; ``None`` uses
        ``urllib``.
    api_key_env
        Environment variable holding the API key.
    """

    model: str = DEFAULT_GEMINI_MODEL
    allow_network: bool = False
    opener: Callable[[Any], Any] | None = None
    api_key_env: str = GEMINI_API_KEY_ENV
    last_request: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.allow_network:
            raise PermissionError(
                "GeminiClient is disabled by default; pass allow_network=True to opt in"
            )

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"{self.api_key_env} is not set; GeminiClient will not attempt a request"
            )
        return key

    def build_request(
        self,
        prompt: str,
        images: Mapping[str, np.ndarray] | None = None,
    ) -> Any:
        """Build (but do not send) the Gemini ``generateContent`` request."""
        import urllib.request

        parts: list[dict[str, Any]] = [{"text": prompt}]
        for camera_name, image in (images or {}).items():
            parts.append(
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64.b64encode(_png_bytes(image)).decode("ascii"),
                    },
                    "camera": camera_name,
                }
            )
        body = {"contents": [{"role": "user", "parts": parts}]}
        url = GEMINI_ENDPOINT.format(model=self.model)
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key(),
            },
            method="POST",
        )
        return request

    def complete(
        self,
        prompt: str,
        images: Mapping[str, np.ndarray] | None = None,
    ) -> str:
        """Send the request and return the first text part of the response."""
        if not self.allow_network:
            raise PermissionError("GeminiClient.complete called without allow_network")
        request = self.build_request(prompt, images)
        self.last_request = request
        opener = self.opener or _urllib_opener
        raw = opener(request).read()
        loaded = json.loads(raw.decode("utf-8"))
        try:
            return str(loaded["candidates"][0]["content"]["parts"][0]["text"])
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(f"unexpected Gemini response shape: {error}") from error
