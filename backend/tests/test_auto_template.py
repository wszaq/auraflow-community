"""Phase A slice 2: "auto" meeting-template resolution + the /classify preview endpoint.
The LLM (classify + enhance) is always mocked; never hits a real Ollama/llama-server."""
import json
import time

import pytest
from starlette.testclient import TestClient

import auraflow.api.summaries as summaries_api
from auraflow import db
from auraflow.app import app
from auraflow.config import Settings


@pytest.fixture(autouse=True)
def _init_db() -> None:
    db.init_db()  # lifespan isn't triggered by bare TestClient(app); make the file runnable alone


def _meeting_with_transcript(client) -> int:
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    db.add_segment(mid, 0, "Yesterday I finished X, today Y, blocked on Z.")
    return mid


def _stub_llm(monkeypatch, *, meeting_template: str = "general") -> None:
    """Standard is_available/default_model stubs so generation reaches the template-resolution
    logic; each test still supplies its own enhance.summarize / classify.classify_meeting fake."""
    monkeypatch.setattr(summaries_api, "load_settings", lambda: Settings(meeting_template=meeting_template))
    monkeypatch.setattr(summaries_api.llm_client, "is_available", _async(True))
    monkeypatch.setattr(summaries_api.llm_client, "default_model", lambda settings: "gemma3:4b")


def _async(value):
    async def f(*args, **kwargs):
        return value
    return f


def _poll_summary_status(client, mid, *, until=("done", "error")) -> str:
    """POST /summary now launches a background job; wait for its summary_status to settle."""
    s = "none"
    for _ in range(200):
        s = client.get(f"/meetings/{mid}").json().get("summary_status", "none")
        if s in until:
            return s
        time.sleep(0.02)
    return s


def test_auto_setting_classifies_and_persists_confidence(monkeypatch) -> None:
    _stub_llm(monkeypatch, meeting_template="auto")

    async def fake_classify(segments, *, model=None, host=None, include_topic=False):
        return {"template": "standup", "confidence": 0.82, "low_confidence": False}

    captured = {}

    async def fake_summarize(segments, **kwargs):
        captured.update(kwargs)
        return {"summary": "s", "action_items": [], "speakers": [], "sections": {}}

    monkeypatch.setattr(summaries_api.classify, "classify_meeting", fake_classify)
    monkeypatch.setattr(summaries_api.enhance, "summarize", fake_summarize)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    r = client.post(f"/meetings/{mid}/summary")
    assert r.status_code == 200
    assert r.json()["summary_status"] == "running"
    assert _poll_summary_status(client, mid) == "done"

    assert captured["template"] == "standup"  # enhance.summarize got the detected template
    fetched = client.get(f"/meetings/{mid}/summary").json()
    assert fetched["template"] == "standup" and fetched["template_confidence"] == 0.82


def test_override_beats_auto_setting_no_classify_call(monkeypatch) -> None:
    _stub_llm(monkeypatch, meeting_template="auto")

    called = {"classify": False}

    async def fake_classify(*args, **kwargs):
        called["classify"] = True
        return {"template": "board", "confidence": 0.9, "low_confidence": False}

    captured = {}

    async def fake_summarize(segments, **kwargs):
        captured.update(kwargs)
        return {"summary": "s", "action_items": [], "speakers": [], "sections": {}}

    monkeypatch.setattr(summaries_api.classify, "classify_meeting", fake_classify)
    monkeypatch.setattr(summaries_api.enhance, "summarize", fake_summarize)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    r = client.post(f"/meetings/{mid}/summary", json={"template": "sales"})
    assert r.status_code == 200
    assert r.json()["summary_status"] == "running"
    assert _poll_summary_status(client, mid) == "done"

    fetched = client.get(f"/meetings/{mid}/summary").json()
    assert fetched["template"] == "sales"
    assert fetched["template_confidence"] is None
    assert captured["template"] == "sales"
    assert called["classify"] is False  # override short-circuits detection


def test_concrete_setting_no_override_no_classify_call(monkeypatch) -> None:
    _stub_llm(monkeypatch, meeting_template="board")

    called = {"classify": False}

    async def fake_classify(*args, **kwargs):
        called["classify"] = True
        return {"template": "general", "confidence": 0.1, "low_confidence": True}

    captured = {}

    async def fake_summarize(segments, **kwargs):
        captured.update(kwargs)
        return {"summary": "s", "action_items": [], "speakers": [], "sections": {}}

    monkeypatch.setattr(summaries_api.classify, "classify_meeting", fake_classify)
    monkeypatch.setattr(summaries_api.enhance, "summarize", fake_summarize)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    r = client.post(f"/meetings/{mid}/summary")
    assert r.status_code == 200
    assert r.json()["summary_status"] == "running"
    assert _poll_summary_status(client, mid) == "done"

    fetched = client.get(f"/meetings/{mid}/summary").json()
    assert fetched["template"] == "board"
    assert fetched["template_confidence"] is None
    assert captured["template"] == "board"
    assert called["classify"] is False


def test_backward_compatible_no_body_still_works(monkeypatch) -> None:
    # The auto-summarize-on-stop hook calls generate_and_store_summary(meeting_id) directly with no
    # override — must still honor settings.meeting_template (including "auto").
    _stub_llm(monkeypatch, meeting_template="general")
    monkeypatch.setattr(summaries_api.enhance, "summarize", _async(
        {"summary": "s", "action_items": [], "speakers": [], "sections": {}}
    ))
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    r = client.post(f"/meetings/{mid}/summary")
    assert r.status_code == 200
    assert r.json()["summary_status"] == "running"
    assert _poll_summary_status(client, mid) == "done"
    assert client.get(f"/meetings/{mid}/summary").json()["template"] == "general"


def test_classify_endpoint_returns_detected_dict(monkeypatch) -> None:
    _stub_llm(monkeypatch)

    async def fake_classify(segments, *, model=None, host=None):
        return {"template": "interview", "confidence": 0.7, "low_confidence": False}

    monkeypatch.setattr(summaries_api.classify, "classify_meeting", fake_classify)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    r = client.post(f"/meetings/{mid}/classify")
    assert r.status_code == 200
    assert r.json() == {"template": "interview", "confidence": 0.7, "low_confidence": False}


def test_classify_endpoint_404_for_missing_meeting(monkeypatch) -> None:
    _stub_llm(monkeypatch)
    client = TestClient(app)
    assert client.post("/meetings/999999/classify").status_code == 404


def test_classify_endpoint_404_for_meeting_without_transcript(monkeypatch) -> None:
    _stub_llm(monkeypatch)
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]  # no segments
    assert client.post(f"/meetings/{mid}/classify").status_code == 404


# --- migration / db round-trip -------------------------------------------------------------


def test_save_and_get_summary_round_trip_template_fields() -> None:
    db.init_db()
    mid = db.create_meeting("Template round-trip", "whisper")["id"]
    saved = db.save_summary(
        mid, "sum", json.dumps([]), "gemma3:4b",
        template="brainstorm", template_confidence=0.65,
    )
    assert saved["template"] == "brainstorm" and saved["template_confidence"] == 0.65

    fetched = db.get_summary(mid)
    assert fetched["template"] == "brainstorm" and fetched["template_confidence"] == 0.65

    # Concrete/no-override path stores a null confidence.
    saved2 = db.save_summary(mid, "sum2", json.dumps([]), "gemma3:4b", template="board")
    assert saved2["template"] == "board" and saved2["template_confidence"] is None


def test_default_summary_uses_detected_vault_prompt_and_saves_report(monkeypatch):
    monkeypatch.setattr(summaries_api, "load_settings", Settings)
    monkeypatch.setattr(summaries_api.llm_client, "is_available", _async(True))
    report = "## Evidence\nThe stack trace showed a missing key."

    async def generate(messages, **kwargs):
        if kwargs.get("fmt") is None:
            assert "## Release and recovery" in messages[0]["content"]
            return report
        assert set(kwargs["fmt"]["properties"]) == {"action_items"}
        return json.dumps({"action_items": []})

    monkeypatch.setattr(summaries_api.llm_client, "chat", generate)
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    db.add_segment(mid, 0, "The incident stopped checkout. The stack trace showed a missing key.")
    assert client.post(f"/meetings/{mid}/summary").status_code == 200
    assert _poll_summary_status(client, mid) == "done"
    saved = client.get(f"/meetings/{mid}/summary").json()
    assert (saved["template"], saved["summary"]) == ("technical", report)
