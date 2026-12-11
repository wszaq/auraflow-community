"""capture_source config field: defaults to mic, persists via PATCH /config."""
import pytest
from starlette.testclient import TestClient

from auraflow import db
from auraflow.app import app


@pytest.fixture(autouse=True)
def _init_db() -> None:
    db.init_db()  # lifespan isn't triggered by bare TestClient(app); make the file runnable alone


def test_capture_source_defaults_to_mic() -> None:
    client = TestClient(app)
    assert client.get("/config").json()["capture_source"] == "mic"


def test_capture_source_patch_persists() -> None:
    client = TestClient(app)
    r = client.patch("/config", json={"capture_source": "both"})
    assert r.status_code == 200 and r.json()["capture_source"] == "both"
    assert client.get("/config").json()["capture_source"] == "both"
