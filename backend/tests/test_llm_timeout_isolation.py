"""The facade must not flatten the two backends' timeouts.

Raising the Windows timeout for Gemma 4 E4B (105-158 s per structured-output call on CPU,
kill-test v3) must leave macOS/Ollama untouched — repo CLAUDE.md requires the Ollama runtime to
stay behaviour-identical.
"""
import inspect

from auraflow.llm import client, llamacpp_client, ollama_client


def test_backends_keep_their_own_timeout_defaults() -> None:
    # llamacpp derives its wait from the context window rather than fixing one in the signature,
    # but at the default 8192 window it is still the 300 s the kill-test called for.
    assert inspect.signature(llamacpp_client.chat).parameters["timeout"].default is None
    assert llamacpp_client._default_timeout(8192) == 300.0
    assert inspect.signature(ollama_client.chat).parameters["timeout"].default == 180.0


def test_the_llamacpp_wait_grows_with_the_context_window() -> None:
    # A 3x window means up to 3x the prompt to evaluate on CPU; a fixed 300 s would turn a slow
    # success into "cannot reach llama-server".
    assert llamacpp_client._default_timeout(24576) == 900.0
    # ...but never shrinks below the measured base.
    assert llamacpp_client._default_timeout(2048) == 300.0


def test_raising_the_llamacpp_wait_leaves_ollama_alone() -> None:
    # repo CLAUDE.md: the macOS/Ollama runtime must stay behaviour-identical.
    assert inspect.signature(ollama_client.chat).parameters["timeout"].default == 180.0
    assert "llm_ctx_size" not in inspect.getsource(ollama_client)


def test_facade_does_not_impose_a_timeout() -> None:
    # None, so each backend falls back to its own default rather than inheriting one value.
    assert inspect.signature(client.chat).parameters["timeout"].default is None


def test_facade_forwards_an_explicit_timeout_only(monkeypatch) -> None:
    seen: list[dict] = []

    async def _fake_chat(messages, **kw):
        seen.append(kw)
        return "ok"

    class _Backend:
        chat = staticmethod(_fake_chat)

    async def _fake_resolve(host):
        return _Backend, "http://127.0.0.1:1"

    monkeypatch.setattr(client, "_resolve", _fake_resolve)

    import asyncio

    asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
    assert "timeout" not in seen[-1]  # omitted → the backend default applies

    asyncio.run(client.chat([{"role": "user", "content": "hi"}], timeout=12.0))
    assert seen[-1]["timeout"] == 12.0
