"""Manual editing of transcript segments + summaries (in-place; no LLM, no re-export)."""
import json

from starlette.testclient import TestClient

from auraflow import db
from auraflow.app import app


def setup_module() -> None:
    db.init_db()


def _meeting(client) -> int:
    return client.post("/meetings", json={"engine": "whisper"}).json()["id"]


def test_edit_segment_text() -> None:
    client = TestClient(app)
    mid = _meeting(client)
    seg = db.add_segment(mid, 0, "helo wrld")

    r = client.patch(f"/meetings/{mid}/segments/{seg['id']}", json={"text": "  hello world  "})
    assert r.status_code == 200 and r.json()["text"] == "hello world"  # trimmed
    assert db.list_segments(mid)[0]["text"] == "hello world"


def test_edit_segment_empty_rejected() -> None:
    client = TestClient(app)
    mid = _meeting(client)
    seg = db.add_segment(mid, 0, "something")
    assert client.patch(f"/meetings/{mid}/segments/{seg['id']}", json={"text": "   "}).status_code == 400


def test_edit_segment_wrong_meeting_404() -> None:
    client = TestClient(app)
    mid_a, mid_b = _meeting(client), _meeting(client)
    seg = db.add_segment(mid_a, 0, "x")
    # The segment belongs to A; editing it via B's path must not reach it.
    assert client.patch(f"/meetings/{mid_b}/segments/{seg['id']}", json={"text": "y"}).status_code == 404
    assert db.list_segments(mid_a)[0]["text"] == "x"  # untouched


def test_edit_summary_in_place_preserves_model_and_speakers() -> None:
    client = TestClient(app)
    mid = _meeting(client)
    db.save_summary(mid, "raw summry", json.dumps(["taks one"]), "gemma3:4b", json.dumps(["Adam"]))

    r = client.patch(
        f"/meetings/{mid}/summary",
        json={"summary": "raw summary", "action_items": ["task one", "   ", "task two"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["summary"] == "raw summary"
    assert body["action_items"] == ["task one", "task two"]  # blank line dropped
    assert body["model"] == "gemma3:4b"  # generation metadata not clobbered by an edit
    assert body["speakers"] == ["Adam"]


def test_edit_summary_missing_404() -> None:
    client = TestClient(app)
    mid = _meeting(client)
    assert client.patch(f"/meetings/{mid}/summary", json={"summary": "x", "action_items": []}).status_code == 404
