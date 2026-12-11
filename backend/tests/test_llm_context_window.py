"""llama-server must get the configured context window, and a too-long prompt must say so.

The window was hard-coded at ``--ctx-size 4096``. A Polish meeting transcript measures
~2.81 chars/token on the qwen2.5 tokenizer, so after the longest vault system prompt (~970
tokens) and room for the JSON answer, 4096 held roughly 7 minutes of meeting. Past that
llama-server answers HTTP 400 ``exceed_context_size_error`` and the report job fails with an
opaque body.

These tests are platform-neutral: ``llama_server`` is only reached when
``llm_backend == "llamacpp"``, which macOS never selects by default.
"""
import asyncio
import json
import subprocess

import pytest

from auraflow import config
from auraflow.llm import llama_server, llamacpp_client


class _FakeProc:
    returncode = 0

    def __init__(self, cmd, **_kw):
        self.cmd = cmd
        self._alive = True

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self._alive = False

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self._alive = False


class _FakeResponse:
    status_code = 200


class _FakeClient:
    def __init__(self, *_a, **_kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def get(self, _url):
        return _FakeResponse()


@pytest.fixture
def spawned(monkeypatch, tmp_path):
    """Run ensure_started() against a fake process + instantly-healthy server; yield the argv."""
    seen: list[list[str]] = []

    def _popen(cmd, **kw):
        seen.append(list(cmd))
        return _FakeProc(cmd, **kw)

    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setattr(llama_server, "_binary_path", lambda: str(binary))
    monkeypatch.setattr(llama_server.models, "is_downloaded", lambda *_a: True)
    monkeypatch.setattr(llama_server.models, "llm_model_path", lambda _id: str(tmp_path / "m.gguf"))
    monkeypatch.setattr(subprocess, "Popen", _popen)
    monkeypatch.setattr(llama_server.httpx, "AsyncClient", _FakeClient)
    llama_server.stop()
    yield seen
    llama_server.stop()


def _settings(**over):
    s = config.Settings(llm_backend="llamacpp", **over)
    return s


def test_ctx_size_comes_from_settings_not_a_hard_coded_4096(monkeypatch, spawned):
    monkeypatch.setattr(llama_server, "load_settings", lambda: _settings(llm_ctx_size=8192))
    assert asyncio.run(llama_server.ensure_started()) is not None
    argv = spawned[0]
    assert argv[argv.index("--ctx-size") + 1] == "8192"


def test_a_custom_ctx_size_is_honoured(monkeypatch, spawned):
    monkeypatch.setattr(llama_server, "load_settings", lambda: _settings(llm_ctx_size=16384))
    asyncio.run(llama_server.ensure_started())
    argv = spawned[0]
    assert argv[argv.index("--ctx-size") + 1] == "16384"


def test_parallel_one_is_explicit(monkeypatch, spawned):
    # The server defaults n_parallel to -1 (auto); with a non-unified KV cache each sequence
    # gets n_ctx / n_seq_max, so without --parallel 1 a request may see a fraction of the window.
    monkeypatch.setattr(llama_server, "load_settings", lambda: _settings())
    asyncio.run(llama_server.ensure_started())
    argv = spawned[0]
    assert argv[argv.index("--parallel") + 1] == "1"


def test_changing_the_ctx_size_relaunches_the_server(monkeypatch, spawned):
    monkeypatch.setattr(llama_server, "load_settings", lambda: _settings(llm_ctx_size=8192))
    asyncio.run(llama_server.ensure_started())
    assert len(spawned) == 1

    asyncio.run(llama_server.ensure_started())
    assert len(spawned) == 1, "same model + same window must reuse the running server"

    monkeypatch.setattr(llama_server, "load_settings", lambda: _settings(llm_ctx_size=16384))
    asyncio.run(llama_server.ensure_started())
    assert len(spawned) == 2, "a changed window must relaunch, not silently keep the old one"
    argv = spawned[1]
    assert argv[argv.index("--ctx-size") + 1] == "16384"


def test_default_ctx_size_is_larger_than_the_old_hard_coded_window():
    assert config.Settings().llm_ctx_size > 4096


def test_exceed_context_size_becomes_a_readable_error():
    body = json.dumps({
        "error": {
            "code": 400,
            "message": "input (12345 tokens) is larger than the max context size (4096 tokens). skipping",
            "type": "exceed_context_size_error",
        }
    })
    err = llamacpp_client._context_error(body)
    assert isinstance(err, llamacpp_client.ContextTooLongError)
    assert err.n_prompt == 12345 and err.n_ctx == 4096
    assert "too long" in str(err) and "12345" in str(err)


def test_a_context_error_is_an_llm_error_but_not_a_backend_specific_one():
    # It lives in llm/errors.py so api/agent.py can recognise it without importing a concrete
    # client, and it must NOT subclass LlamaCppError — the facade flattens that one to LlmError,
    # which would throw away the type and the token counts before the API layer sees them.
    from auraflow.llm import errors
    assert issubclass(errors.ContextTooLongError, errors.LlmError)
    assert not issubclass(errors.ContextTooLongError, llamacpp_client.LlamaCppError)
    assert llamacpp_client.ContextTooLongError is errors.ContextTooLongError


def test_other_400s_are_not_mistaken_for_a_context_overflow():
    assert llamacpp_client._context_error(json.dumps({"error": {"type": "invalid_request_error"}})) is None
    assert llamacpp_client._context_error("not json at all") is None


def test_chat_raises_the_context_error_on_a_400(monkeypatch):
    body = json.dumps({
        "error": {
            "message": "input (9000 tokens) is larger than the max context size (8192 tokens). skipping",
            "type": "exceed_context_size_error",
        }
    })

    class _Resp:
        status_code = 400
        text = body

    class _Client:
        def __init__(self, *_a, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            return _Resp()

    monkeypatch.setattr(llamacpp_client.httpx, "AsyncClient", _Client)
    with pytest.raises(llamacpp_client.ContextTooLongError) as excinfo:
        asyncio.run(llamacpp_client.chat([{"role": "user", "content": "hi"}], host="http://x"))
    assert excinfo.value.n_ctx == 8192


def test_structured_counts_are_preferred_over_the_prose_message():
    # llama.cpp adds n_prompt_tokens / n_ctx to this error type; the prose has two wordings.
    body = json.dumps({
        "error": {
            "type": "exceed_context_size_error",
            "message": "something the regex has never seen",
            "n_prompt_tokens": 30000,
            "n_ctx": 16384,
        }
    })
    err = llamacpp_client._context_error(body)
    assert err.n_prompt == 30000 and err.n_ctx == 16384


def test_the_other_server_wording_still_parses_without_structured_counts():
    # The splittable-prompt path words it differently; only the prose is guaranteed on an older build.
    body = json.dumps({
        "error": {
            "type": "exceed_context_size_error",
            "message": "request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it",
        }
    })
    err = llamacpp_client._context_error(body)
    assert err.n_prompt == 9000 and err.n_ctx == 8192


def test_the_right_type_with_unparseable_prose_still_gives_a_readable_error():
    body = json.dumps({"error": {"type": "exceed_context_size_error", "message": "???"}})
    err = llamacpp_client._context_error(body)
    assert isinstance(err, llamacpp_client.ContextTooLongError)
    assert err.n_prompt is None and err.n_ctx is None
    assert "too long" in str(err)


def test_at_the_largest_window_the_advice_stops_saying_raise_it():
    body = json.dumps({
        "error": {
            "type": "exceed_context_size_error",
            "message": "x",
            "n_prompt_tokens": 40000,
            "n_ctx": config.MAX_CTX_SIZE,
        }
    })
    assert "already at its largest" in str(llamacpp_client._context_error(body))


def test_a_cut_off_answer_raises_instead_of_degrading_to_raw_text():
    # finish_reason "length" = generation stopped at the window, so structured JSON is truncated.
    # Unguarded it reaches enhance.py, fails to parse, and silently becomes a raw-text summary.
    class _Resp:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"choices": [{"finish_reason": "length", "message": {"content": '{"key_poi'}}]}

    class _Client:
        def __init__(self, *_a, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            return _Resp()

    import pytest as _pytest
    monkey = _pytest.MonkeyPatch()
    monkey.setattr(llamacpp_client.httpx, "AsyncClient", _Client)
    try:
        with _pytest.raises(llamacpp_client.ContextTooLongError, match="cut off"):
            asyncio.run(llamacpp_client.chat([{"role": "user", "content": "hi"}], host="http://x"))
    finally:
        monkey.undo()


def test_a_normal_answer_is_returned_unchanged(monkeypatch):
    class _Resp:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}

    class _Client:
        def __init__(self, *_a, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            return _Resp()

    monkeypatch.setattr(llamacpp_client.httpx, "AsyncClient", _Client)
    assert asyncio.run(llamacpp_client.chat([{"role": "user", "content": "hi"}], host="http://x")) == "{}"


def test_an_out_of_range_ctx_size_is_clamped(monkeypatch, spawned):
    monkeypatch.setattr(llama_server, "load_settings", lambda: _settings(llm_ctx_size=999_999))
    asyncio.run(llama_server.ensure_started())
    argv = spawned[0]
    assert argv[argv.index("--ctx-size") + 1] == str(config.MAX_CTX_SIZE)


def test_the_ui_choices_are_the_backend_choices():
    # Settings.tsx hardcodes the same three values; this is the backend half of that pair.
    assert config.CTX_SIZE_CHOICES == (8192, 16384, 24576)
    assert config.Settings().llm_ctx_size in config.CTX_SIZE_CHOICES


def test_patch_config_round_trips_llm_ctx_size():
    from fastapi.testclient import TestClient

    from auraflow.app import app

    with TestClient(app) as client:
        before = client.get("/config").json()["llm_ctx_size"]
        try:
            assert client.patch("/config", json={"llm_ctx_size": 16384}).status_code == 200
            assert client.get("/config").json()["llm_ctx_size"] == 16384
        finally:
            client.patch("/config", json={"llm_ctx_size": before})
