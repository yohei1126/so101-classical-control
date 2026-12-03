"""Tests for the LLM adapters: StubLLM and the guarded GeminiClient (Issue #54).

The GeminiClient tests use a fake transport (an object with ``read()``) and
assert on the request shape. No test opens a socket: the adapter is opt-in and
its default construction raises, which the tests verify before anything else.
"""

from __future__ import annotations

import base64
import json

import numpy as np
import pytest

from so101_classical_control.agent.llm import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_API_KEY_ENV,
    GeminiClient,
    StubLLM,
)


def test_stub_llm_returns_scripted_and_records_calls() -> None:
    llm = StubLLM(["one", "two"])
    images = {"wrist_cam": np.zeros((2, 2, 3), np.uint8), "top_cam": np.zeros((2, 2, 3), np.uint8)}
    assert llm.complete("first") == "one"
    assert llm.complete("second", images=images) == "two"
    assert llm.remaining == 0
    assert llm.calls[0]["image_keys"] == ()
    assert llm.calls[1]["image_keys"] == ("top_cam", "wrist_cam")


def test_stub_llm_runs_out_loudly() -> None:
    llm = StubLLM(["only"])
    llm.complete("a")
    with pytest.raises(RuntimeError, match="ran out"):
        llm.complete("b")


def test_gemini_client_disabled_by_default() -> None:
    with pytest.raises(PermissionError, match="disabled by default"):
        GeminiClient()


def test_gemini_client_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GEMINI_API_KEY_ENV, raising=False)
    client = GeminiClient(allow_network=True)
    with pytest.raises(RuntimeError, match=GEMINI_API_KEY_ENV):
        client.build_request("hello")


def test_gemini_client_builds_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GEMINI_API_KEY_ENV, "test-key-not-real")
    client = GeminiClient(allow_network=True, model="gemini-2.0-flash")
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    request = client.build_request("say hi", images={"top_cam": image})

    assert request.get_method() == "POST"
    assert request.full_url.endswith(f"/models/{client.model}:generateContent")
    assert request.get_header("X-goog-api-key") == "test-key-not-real"
    body = json.loads(request.data.decode("utf-8"))
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": "say hi"}
    inline = parts[1]["inlineData"]
    assert inline["mimeType"] == "image/png"
    # The image is a real PNG built with the stdlib encoder.
    assert base64.b64decode(inline["data"]).startswith(b"\x89PNG\r\n\x1a\n")


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def test_gemini_client_complete_with_mocked_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GEMINI_API_KEY_ENV, "test-key-not-real")
    seen = {}

    def fake_opener(request):  # noqa: ANN001
        seen["url"] = request.full_url
        seen["method"] = request.get_method()
        payload = {"candidates": [{"content": {"parts": [{"text": "hello from gemini"}]}}]}
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    client = GeminiClient(allow_network=True, opener=fake_opener, model=DEFAULT_GEMINI_MODEL)
    text = client.complete("prompt text", images={"top_cam": np.zeros((2, 2, 3), np.uint8)})
    assert text == "hello from gemini"
    assert seen["method"] == "POST"
    assert client.model in seen["url"]
    assert client.last_request is not None


def test_gemini_client_rejects_unexpected_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GEMINI_API_KEY_ENV, "test-key-not-real")

    def fake_opener(request):  # noqa: ANN001
        return _FakeResponse(b'{"unexpected": true}')

    client = GeminiClient(allow_network=True, opener=fake_opener)
    with pytest.raises(RuntimeError, match="unexpected Gemini response shape"):
        client.complete("prompt")


def test_gemini_complete_checks_network_flag_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GEMINI_API_KEY_ENV, "test-key-not-real")
    client = GeminiClient(allow_network=True, opener=lambda request: _FakeResponse(b"{}"))
    # Flip the flag off after construction; complete must refuse.
    client.allow_network = False
    with pytest.raises(PermissionError, match="without allow_network"):
        client.complete("prompt")
