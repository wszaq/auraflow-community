"""Session diagnostics: bounded log buffer + error flag feeding the bug-report UI."""
import logging

import pytest
from starlette.testclient import TestClient

from auraflow import diagnostics
from auraflow.app import app


@pytest.fixture(autouse=True)
def _reset_diagnostics() -> None:
    diagnostics.install()  # lifespan isn't triggered by bare TestClient(app)
    diagnostics.reset()


def test_fresh_state_has_no_error() -> None:
    assert diagnostics.had_error() is False

    r = TestClient(app).get("/diagnostics")
    assert r.status_code == 200
    assert r.json()["has_error"] is False


def test_error_log_flips_flag_and_appears_in_log() -> None:
    logging.getLogger("auraflow.test").error("boom-xyz")

    assert diagnostics.had_error() is True

    r = TestClient(app).get("/diagnostics")
    body = r.json()
    assert body["has_error"] is True
    assert "boom-xyz" in body["log"]


def test_warning_appears_in_log_but_does_not_flip_flag() -> None:
    logging.getLogger("auraflow.test").warning("just-a-warning")

    assert diagnostics.had_error() is False
    assert "just-a-warning" in diagnostics.get_log_text()


def test_env_has_expected_keys() -> None:
    e = diagnostics.env()
    assert set(["version", "platform", "python"]).issubset(e.keys())
