"""Per-meeting RODO consent log: append-only JSONL storage + REST endpoints."""
import pytest
from starlette.testclient import TestClient

from auraflow import consent, db
from auraflow.app import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _init_db() -> None:
    db.init_db()  # lifespan isn't triggered by bare TestClient(app); make the file runnable alone
    consent.log_path().unlink(missing_ok=True)  # isolate tests sharing the session's AURAFLOW_DATA_DIR


def test_append_consent_writes_a_line_and_returns_the_entry() -> None:
    entry = consent.append_consent(42, True)
    assert entry["meeting_id"] == 42
    assert entry["acknowledged"] is True
    assert isinstance(entry["ts"], str) and entry["ts"]


def test_list_consent_returns_empty_when_no_file() -> None:
    assert consent.list_consent() == []


def test_list_consent_returns_entries_in_append_order() -> None:
    consent.append_consent(1, True)
    consent.append_consent(2, True)
    consent.append_consent(3, False)
    entries = consent.list_consent()
    assert [e["meeting_id"] for e in entries] == [1, 2, 3]


def test_list_consent_skips_corrupt_and_blank_lines() -> None:
    consent.append_consent(1, True)
    with consent.log_path().open("a") as f:
        f.write("\n")
        f.write("not json\n")
        f.write("   \n")
    consent.append_consent(2, True)
    entries = consent.list_consent()
    assert [e["meeting_id"] for e in entries] == [1, 2]


def test_post_then_get_consent_round_trips() -> None:
    r = client.post("/consent", json={"meeting_id": 7, "acknowledged": True})
    assert r.status_code == 200
    posted = r.json()
    assert posted["meeting_id"] == 7 and posted["acknowledged"] is True

    r = client.get("/consent")
    assert r.status_code == 200
    entries = r.json()["entries"]
    assert len(entries) == 1
    assert entries[0]["meeting_id"] == 7


def test_export_consent_returns_attachment_with_logged_meeting_id() -> None:
    client.post("/consent", json={"meeting_id": 99, "acknowledged": True})
    r = client.get("/consent/export")
    assert r.status_code == 200
    assert r.headers["content-disposition"] == 'attachment; filename="auraflow-consent-log.jsonl"'
    assert "99" in r.text
