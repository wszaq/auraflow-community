from starlette.testclient import TestClient

from auraflow.app import app
from auraflow.llm import ollama_models


def test_ollama_models_unreachable(monkeypatch) -> None:
    async def unreachable(host):
        return None

    monkeypatch.setattr(ollama_models, "list_installed", unreachable)
    body = TestClient(app).get("/ollama/models").json()
    assert body["reachable"] is False
    assert body["installed"] == []
    assert any(s["name"] == "qwen2.5:1.5b" for s in body["suggestions"])


def test_ollama_models_reachable(monkeypatch) -> None:
    async def installed(host):
        return [{"name": "gemma3:4b", "size_bytes": 123}]

    monkeypatch.setattr(ollama_models, "list_installed", installed)
    body = TestClient(app).get("/ollama/models").json()
    assert body["reachable"] is True
    assert body["installed"][0]["name"] == "gemma3:4b"


def test_ollama_pull_requires_name() -> None:
    res = TestClient(app).post("/ollama/pull", json={"name": "   "})
    assert res.status_code == 400
