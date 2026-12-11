"""Phase B — grounded recommended_actions: draft follow-up email + owner/due tasks + decisions to
confirm. Object-shaped (its own db column/render block), off unless `settings.recommend_actions`.
LLM mocked throughout — never hits a real Ollama/llama-server."""
import asyncio
import json
import threading
import time

import pytest
from starlette.testclient import TestClient

import auraflow.api.summaries as summaries_api
from auraflow import db
from auraflow.app import app
from auraflow.config import Settings
from auraflow.llm import client, enhance, prompts


@pytest.fixture(autouse=True)
def _init_db() -> None:
    db.init_db()  # lifespan isn't triggered by bare TestClient(app); make the file runnable alone


def _async(value):
    async def f(*args, **kwargs):
        return value
    return f


def _chat(name="Adam", responses=("{}",)):
    """chat() stub: name-extraction calls (fmt=SPEAKER_NAME_SCHEMA, used by build_roster) return
    {"name": name}; every other call (recommend_actions itself) returns the scripted responses in
    order (last repeats)."""
    st = {"i": 0}

    async def chat(messages, *, fmt=None, model=None, host=None, options=None, timeout=180.0):
        if fmt is prompts.SPEAKER_NAME_SCHEMA:
            return json.dumps({"name": name})
        r = responses[min(st["i"], len(responses) - 1)]
        st["i"] += 1
        return r

    chat.st = st
    return chat


# --- enhance.recommend_actions (pure, LLM mocked) -----------------------------------------------


def test_owner_grounding_keeps_roster_owner_drops_invented(monkeypatch) -> None:
    resp = json.dumps({
        "followup_email": "Thanks for the call today.",
        "tasks": [
            {"owner": "Adam", "task": "send the proposal", "due": None},
            {"owner": "Kotara", "task": "follow up with legal", "due": None},
            {"owner": None, "task": "  ", "due": None},  # blank task text — must be dropped
        ],
        "decisions_to_confirm": [],
    })
    monkeypatch.setattr(client, "chat", _chat(name="Adam", responses=[resp]))
    r = asyncio.run(enhance.recommend_actions([{"text": "Hi, I'm Adam."}], model="x"))

    assert len(r["tasks"]) == 2  # the blank-text task was skipped
    assert r["tasks"][0] == {"owner": "Adam", "task": "send the proposal", "due": None}
    assert r["tasks"][1]["owner"] is None  # invented name dropped
    assert r["tasks"][1]["task"] == "follow up with legal"  # task text kept


def test_due_kept_when_stated_null_when_invented(monkeypatch) -> None:
    resp = json.dumps({
        "followup_email": "",
        "tasks": [
            {"owner": None, "task": "ship the report", "due": "next Friday"},
            {"owner": None, "task": "review the doc", "due": None},
        ],
        "decisions_to_confirm": [],
    })
    monkeypatch.setattr(client, "chat", _chat(responses=[resp]))
    r = asyncio.run(enhance.recommend_actions([{"text": "no self-intros here"}], model="x"))

    assert r["tasks"][0]["due"] == "next Friday"
    assert r["tasks"][1]["due"] is None


def test_empty_when_nothing_actionable(monkeypatch) -> None:
    resp = json.dumps({"followup_email": "", "tasks": [], "decisions_to_confirm": []})
    monkeypatch.setattr(client, "chat", _chat(responses=[resp]))
    r = asyncio.run(enhance.recommend_actions([{"text": "just chit-chat, nothing to do"}], model="x"))
    assert r == {"followup_email": "", "tasks": [], "decisions_to_confirm": []}


def test_parse_failure_returns_empty_no_exception(monkeypatch) -> None:
    monkeypatch.setattr(client, "chat", _chat(responses=["this is not JSON at all"]))
    r = asyncio.run(enhance.recommend_actions([{"text": "hello"}], model="x"))
    assert r == {"followup_email": "", "tasks": [], "decisions_to_confirm": []}


def test_decisions_to_confirm_passthrough(monkeypatch) -> None:
    resp = json.dumps({
        "followup_email": "We agreed to launch on Monday.",
        "tasks": [],
        "decisions_to_confirm": ["Launch on Monday", "Use the new pricing tier"],
    })
    monkeypatch.setattr(client, "chat", _chat(responses=[resp]))
    r = asyncio.run(enhance.recommend_actions([{"text": "we decided to launch monday"}], model="x"))
    assert r["followup_email"] == "We agreed to launch on Monday."
    assert r["decisions_to_confirm"] == ["Launch on Monday", "Use the new pricing tier"]


# --- generate_and_store_summary wiring (settings gate + persistence) ----------------------------


def _stub_llm(monkeypatch, *, recommend_actions: bool) -> None:
    monkeypatch.setattr(summaries_api, "load_settings", lambda: Settings(recommend_actions=recommend_actions))
    monkeypatch.setattr(summaries_api.llm_client, "is_available", _async(True))
    monkeypatch.setattr(summaries_api.llm_client, "default_model", lambda settings: "gemma3:4b")
    monkeypatch.setattr(summaries_api.enhance, "summarize", _async(
        {"summary": "s", "action_items": [], "speakers": [], "sections": {}}
    ))


def _meeting_with_transcript(client) -> int:
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    db.add_segment(mid, 0, "we should follow up next week")
    return mid


def _poll_summary_status(client, mid, *, until=("done", "error")) -> str:
    """POST /summary now launches a background job; wait for its summary_status to settle."""
    s = "none"
    for _ in range(200):
        s = client.get(f"/meetings/{mid}").json().get("summary_status", "none")
        if s in until:
            return s
        time.sleep(0.02)
    return s


def test_recommend_actions_on_persists_and_returns(monkeypatch) -> None:
    _stub_llm(monkeypatch, recommend_actions=True)
    actions = {
        "followup_email": "Hi team, thanks for joining.",
        "tasks": [{"owner": "Adam", "task": "send notes", "due": None}],
        "decisions_to_confirm": [],
    }
    monkeypatch.setattr(summaries_api.enhance, "recommend_actions", _async(actions))

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    r = client.post(f"/meetings/{mid}/summary")
    assert r.status_code == 200
    assert r.json()["summary_status"] == "running"
    assert _poll_summary_status(client, mid) == "done"

    fetched = client.get(f"/meetings/{mid}/summary").json()
    assert fetched["recommended_actions"] == actions


def test_recommend_actions_off_stores_none(monkeypatch) -> None:
    _stub_llm(monkeypatch, recommend_actions=False)
    called = {"recommend": False}

    async def fake_recommend(*args, **kwargs):
        called["recommend"] = True
        return {"followup_email": "", "tasks": [], "decisions_to_confirm": []}

    monkeypatch.setattr(summaries_api.enhance, "recommend_actions", fake_recommend)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    r = client.post(f"/meetings/{mid}/summary")
    assert r.status_code == 200
    assert r.json()["summary_status"] == "running"
    assert _poll_summary_status(client, mid) == "done"

    fetched = client.get(f"/meetings/{mid}/summary").json()
    assert fetched["recommended_actions"] is None
    assert called["recommend"] is False  # gated off — never called


def test_windows_agent_can_force_actions_while_manual_toggle_is_off(monkeypatch) -> None:
    _stub_llm(monkeypatch, recommend_actions=False)
    actions = {"followup_email": "Hi", "tasks": [], "decisions_to_confirm": []}
    monkeypatch.setattr(summaries_api.enhance, "recommend_actions", _async(actions))
    client = TestClient(app)
    mid = _meeting_with_transcript(client)

    result = asyncio.run(
        summaries_api.generate_and_store_summary(mid, force_recommend_actions=True)
    )

    assert result["recommended_actions"] == actions


@pytest.mark.parametrize("auto_export", [False, True])
def test_agent_summary_keeps_auto_export_independently_gated(monkeypatch, auto_export) -> None:
    monkeypatch.setattr(
        summaries_api,
        "load_settings",
        lambda: Settings(
            recommend_actions=False,
            auto_export=auto_export,
            obsidian_vault_path="C:/isolated-vault",
        ),
    )
    monkeypatch.setattr(summaries_api.llm_client, "is_available", _async(True))
    monkeypatch.setattr(summaries_api.llm_client, "default_model", lambda settings: "gemma3:4b")
    monkeypatch.setattr(
        summaries_api.enhance,
        "summarize",
        _async({"summary": "s", "action_items": [], "speakers": [], "sections": {}}),
    )
    monkeypatch.setattr(
        summaries_api.enhance,
        "recommend_actions",
        _async({"followup_email": "Hi", "tasks": [], "decisions_to_confirm": []}),
    )
    exported = []
    monkeypatch.setattr(summaries_api.obsidian, "export_meeting", lambda *args: exported.append(args) or [])
    monkeypatch.setattr(summaries_api.db, "set_obsidian_exported", lambda mid: "now")
    client = TestClient(app)
    mid = _meeting_with_transcript(client)

    asyncio.run(summaries_api.generate_and_store_summary(mid, force_recommend_actions=True))

    assert bool(exported) is auto_export


# --- db round-trip -------------------------------------------------------------------------------


def test_save_and_get_summary_round_trip_recommended_actions() -> None:
    mid = db.create_meeting("Actions round-trip", "whisper")["id"]
    actions = {
        "followup_email": "Hi",
        "tasks": [{"owner": "Adam", "task": "do x", "due": "Friday"}],
        "decisions_to_confirm": ["ship it"],
    }
    saved = db.save_summary(
        mid, "sum", json.dumps([]), "gemma3:4b", recommended_actions_json=json.dumps(actions)
    )
    assert json.loads(saved["recommended_actions"]) == actions

    fetched = db.get_summary(mid)
    assert json.loads(fetched["recommended_actions"]) == actions

    # default (no actions passed) stores null, not the literal string "null"
    saved2 = db.save_summary(mid, "sum2", json.dumps([]), "gemma3:4b")
    assert saved2["recommended_actions"] is None


def test_summary_cancel_discards_model_result_and_skips_side_effects(monkeypatch) -> None:
    settings = Settings(
        auto_export=True,
        obsidian_vault_path="C:/isolated-vault",
        webhook_url="http://127.0.0.1:9/hook",
    )
    monkeypatch.setattr(summaries_api, "load_settings", lambda: settings)
    monkeypatch.setattr(summaries_api.llm_client, "is_available", _async(True))
    monkeypatch.setattr(summaries_api.llm_client, "default_model", lambda _settings: "test-model")
    started = threading.Event()
    release = threading.Event()

    async def blocked_summary(*_args, **_kwargs):
        started.set()
        assert release.wait(5)
        return {"summary": "must be discarded", "action_items": [], "speakers": [], "sections": {}}

    exported = []
    webhooked = []

    async def post_webhook(*args, **kwargs):
        webhooked.append((args, kwargs))

    monkeypatch.setattr(summaries_api.enhance, "summarize", blocked_summary)
    monkeypatch.setattr(summaries_api.obsidian, "export_meeting", lambda *args: exported.append(args))
    monkeypatch.setattr(summaries_api.webhook, "post", post_webhook)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.save_summary(mid, "prior summary", "[]", "old-model")
    try:
        assert client.post(f"/meetings/{mid}/summary").status_code == 200
        assert started.wait(5)
        assert client.post(f"/meetings/{mid}/job/cancel").json()["state"] == "cancelling"
    finally:
        release.set()

    assert summaries_api.coordinator.wait_until_idle(5)
    assert db.get_meeting(mid)["summary_status"] == "none"
    assert db.get_summary(mid)["summary"] == "prior summary"
    assert exported == []
    assert webhooked == []
