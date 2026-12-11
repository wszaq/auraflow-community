"""Exercise automatic summaries through the config and transcription APIs."""
import pytest
from starlette.testclient import TestClient

from auraflow import db
from auraflow.api import agent, transcribe
from auraflow.app import app
from auraflow.config import Settings, meeting_audio_path, save_settings


def test_old_config_patch_updates_the_single_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    client = TestClient(app)
    changed = client.patch("/config", json={"auto_agent": True}).json()
    assert changed["auto_summarize"] is True
    assert "auto_agent" not in changed
    changed = client.patch("/config", json={"auto_agent": True, "auto_summarize": False}).json()
    assert changed["auto_summarize"] is False
    assert client.get("/config").json()["auto_summarize"] is False


@pytest.mark.parametrize("enabled,requested,expected", [
    (True, "auto", "technical"),
    (True, "sales", "sales"),
    (False, "auto", None),
])
def test_transcribed_report_uses_same_template_as_manual_summary(
    monkeypatch, tmp_path, enabled, requested, expected,
):
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    db.init_db()
    save_settings(Settings(auto_summarize=enabled, meeting_template=requested))
    client = TestClient(app)
    mid = db.create_meeting("Meeting", "whisper")["id"]
    meeting_audio_path(mid).write_bytes(b"fake wav")
    monkeypatch.setattr(transcribe.model_catalog, "is_downloaded", lambda *_a: True)
    monkeypatch.setattr(transcribe, "transcribe_wav", lambda *_a: [
        {"text": "The incident stopped checkout. The stack trace showed a missing key."},
    ])
    detections = []
    original = agent.classify.select_template

    def select(text):
        detections.append(text)
        return original(text)

    async def available():
        return True

    async def topic(*_args, **_kwargs):
        return "Checkout incident"

    generated = []

    async def summarize(_segments, *, template, **_kwargs):
        generated.append(template)
        return {"summary": "Report", "speakers": [], "action_items": [], "sections": {}}

    async def actions(*_args, **_kwargs):
        return {}

    monkeypatch.setattr(agent.classify, "select_template", select)
    monkeypatch.setattr(agent.classify, "meeting_topic", topic)
    monkeypatch.setattr(agent.summaries.llm_client, "is_available", available)
    monkeypatch.setattr(agent.summaries.enhance, "summarize", summarize)
    monkeypatch.setattr(agent.summaries.enhance, "recommend_actions", actions)

    assert client.post(f"/meetings/{mid}/transcribe").status_code == 200
    assert agent.coordinator.wait_until_idle(5)
    assert generated == ([expected] if enabled else [])
    if enabled:
        auto = client.get(f"/meetings/{mid}/summary").json()
        assert auto["template"] == expected
        assert client.post(f"/meetings/{mid}/summary").status_code == 200
        assert agent.coordinator.wait_until_idle(5)
        manual = client.get(f"/meetings/{mid}/summary").json()
        assert (manual["template"], manual["template_confidence"]) == (
            auto["template"], auto["template_confidence"],
        )
        assert generated == [expected, expected]
    assert len(detections) == (2 if enabled and requested == "auto" else 0)
