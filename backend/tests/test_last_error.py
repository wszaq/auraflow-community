"""A failure the user can act on must reach the screen, and nothing else may.

Before this, `_agent_error` / `_summary_error` stored only the `error` status: the reason lived
in the log and `GET /diagnostics`, so the detail screen said "Automatic summary failed." and
nothing more. Adam chose "fail with a clear message" as the behaviour above the context window
(2026-12-09), which only works if the message is visible.
"""
from auraflow import db
from auraflow.api import agent as agent_api
from auraflow.api import summaries as summaries_api
from auraflow.llm import errors as llm_errors
from auraflow.llm import llamacpp_client


def _meeting() -> int:
    db.init_db()
    return db.create_meeting("Test", "whisper")["id"]


def test_user_facing_lets_a_context_overflow_through():
    err = llm_errors.ContextTooLongError("too long, shorten it", n_prompt=30000, n_ctx=16384)
    assert llm_errors.user_facing(err) == "too long, shorten it"


def test_user_facing_hides_everything_else():
    # An allow-list, so a traceback, a file path or a model id can never reach the UI.
    for err in (
        RuntimeError("/Users/example/secret/path.gguf not found"),
        ValueError("boom"),
        llamacpp_client.LlamaCppError("llama-server returned 500: <html>…"),
        OSError("disk full"),
    ):
        assert llm_errors.user_facing(err) is None


def test_the_agent_path_stores_a_context_overflow():
    mid = _meeting()
    agent_api._agent_error(mid, llm_errors.ContextTooLongError("shorten the meeting"))
    m = db.get_meeting(mid)
    assert m["agent_status"] == "error"
    assert m["last_error"] == "shorten the meeting"


def test_the_agent_path_stores_nothing_for_an_ordinary_failure():
    mid = _meeting()
    agent_api._agent_error(mid, RuntimeError("meeting has no usable transcript"))
    m = db.get_meeting(mid)
    assert m["agent_status"] == "error"
    assert m["last_error"] is None, "the screen must keep its generic wording"


def test_the_manual_summary_path_stores_it_too():
    mid = _meeting()
    summaries_api._summary_error(mid, llm_errors.ContextTooLongError("shorten the meeting"))
    m = db.get_meeting(mid)
    assert m["summary_status"] == "error" and m["last_error"] == "shorten the meeting"


def test_a_new_run_clears_the_previous_reason():
    mid = _meeting()
    agent_api._agent_error(mid, llm_errors.ContextTooLongError("shorten the meeting"))
    assert db.get_meeting(mid)["last_error"] is not None

    db.set_agent_status(mid, "running")
    assert db.get_meeting(mid)["last_error"] is None, "a retry must not show the old reason"


def test_a_success_on_either_path_clears_it():
    for setter, status_col in (
        (db.set_agent_status, "agent_status"),
        (db.set_summary_status, "summary_status"),
    ):
        mid = _meeting()
        db.set_last_error(mid, "stale")
        setter(mid, "done")
        m = db.get_meeting(mid)
        assert m[status_col] == "done" and m["last_error"] is None


def test_setting_the_error_status_does_not_wipe_the_reason():
    # _agent_error writes the status first and the message second; if the status write cleared
    # last_error, the order would silently lose every message.
    mid = _meeting()
    db.set_agent_status(mid, "error")
    db.set_last_error(mid, "shorten the meeting")
    db.set_agent_status(mid, "error")
    assert db.get_meeting(mid)["last_error"] == "shorten the meeting"


def test_last_error_reaches_the_api():
    from fastapi.testclient import TestClient

    from auraflow.app import app

    mid = _meeting()
    agent_api._agent_error(mid, llm_errors.ContextTooLongError("shorten the meeting"))
    with TestClient(app) as client:
        body = client.get(f"/meetings/{mid}").json()
        assert body["last_error"] == "shorten the meeting"


def test_a_length_finish_from_an_output_cap_is_not_a_context_error():
    # options is a passthrough dict, so a later call site could cap output. A "length" finish
    # well under the window must not put "raise the context window" on screen.
    assert llamacpp_client._cut_by_the_window({"usage": {"total_tokens": 300}}, 8192) is False
    assert llamacpp_client._cut_by_the_window({"usage": {"total_tokens": 8190}}, 8192) is True
    # No usage reported: nothing in auraflow caps output, so the window is the only explanation.
    assert llamacpp_client._cut_by_the_window({}, 8192) is True


def test_chat_answers_413_with_the_reason(monkeypatch):
    from fastapi.testclient import TestClient

    from auraflow.app import app
    from auraflow.llm import chat as llm_chat

    mid = _meeting()
    db.add_segment(mid, 0, "Cześć wszystkim.", 0)

    async def _available(*_a, **_kw):
        return True

    async def _ask(*_a, **_kw):
        raise llm_errors.ContextTooLongError("shorten the meeting")

    monkeypatch.setattr("auraflow.api.chat.llm_client.is_available", _available)
    monkeypatch.setattr(llm_chat, "ask", _ask)
    with TestClient(app) as client:
        r = client.post(f"/meetings/{mid}/chat", json={"question": "co ustalono?"})
    assert r.status_code == 413
    assert r.json()["detail"] == "shorten the meeting"
