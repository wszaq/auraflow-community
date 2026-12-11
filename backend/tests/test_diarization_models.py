"""Diarization models surface in the catalog/Model Manager API."""
import hashlib
import urllib.request

import pytest
from starlette.testclient import TestClient

from auraflow.app import app
from auraflow.engines import models, registry


class _FakeResp:
    """Minimal stand-in for urllib's HTTP response, streamed in read() chunks."""

    def __init__(self, data: bytes) -> None:
        self._buf = data
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n: int) -> bytes:
        chunk, self._buf = self._buf[:n], self._buf[n:]
        return chunk

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *a) -> bool:
        return False


def test_catalog_has_diarization_entries() -> None:
    assert models.get_model("diarization", "segmentation") is not None
    assert models.get_model("diarization", "embedding") is not None
    # not downloaded in the throwaway test data dir
    assert models.is_downloaded("diarization", "segmentation") is False
    assert models.diarization_ready() is False
    assert models.diarization_model_path("embedding").endswith("embedding.onnx")


def test_models_endpoint_lists_diarization() -> None:
    client = TestClient(app)
    body = client.get("/models").json()
    ids = {m["id"] for m in body["diarization"]}
    assert ids == {"segmentation", "embedding"}
    for m in body["diarization"]:
        assert m["downloaded"] is False
        assert set(m) >= {"id", "label", "size_bytes", "note", "downloaded", "downloading", "progress", "error"}
    # the engine toggle lists exactly the engines available on this platform
    assert [e["engine"] for e in body["engines"]] == registry.available()


def test_diarization_download_accepts_matching_hash(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(models, "_diarization_root", lambda: str(tmp_path))
    payload = b"pretend-onnx-bytes" * 4096
    monkeypatch.setitem(
        models._DIARIZATION_MODELS,
        "embedding",
        {**models._DIARIZATION_MODELS["embedding"], "sha256": hashlib.sha256(payload).hexdigest()},
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda url: _FakeResp(payload))

    models._download_diarization(models._Job(engine="diarization", model_id="embedding"))
    assert models.is_downloaded("diarization", "embedding") is True
    assert models.diarization_model_intact("embedding") is True


def test_diarization_download_rejects_corrupt_download(tmp_path, monkeypatch) -> None:
    """A truncated/garbage body whose hash doesn't match the pin is rejected and cleaned up,
    rather than landing a broken .onnx that only crashes sherpa much later."""
    monkeypatch.setattr(models, "_diarization_root", lambda: str(tmp_path))
    monkeypatch.setitem(
        models._DIARIZATION_MODELS,
        "embedding",
        {**models._DIARIZATION_MODELS["embedding"], "sha256": "0" * 64},
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda url: _FakeResp(b"truncated-garbage"))

    with pytest.raises(RuntimeError, match="corrupted"):
        models._download_diarization(models._Job(engine="diarization", model_id="embedding"))
    # nothing left on disk — the corrupt file is not accepted
    assert models.is_downloaded("diarization", "embedding") is False


def test_diarization_model_intact_detects_corruption(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(models, "_diarization_root", lambda: str(tmp_path))
    payload = b"good-bytes" * 100
    monkeypatch.setitem(
        models._DIARIZATION_MODELS,
        "embedding",
        {**models._DIARIZATION_MODELS["embedding"], "sha256": hashlib.sha256(payload).hexdigest()},
    )
    path = tmp_path / "embedding.onnx"

    assert models.diarization_model_intact("embedding") is False  # missing
    path.write_bytes(payload)
    assert models.diarization_model_intact("embedding") is True  # matches pin
    path.write_bytes(b"corrupt")
    assert models.diarization_model_intact("embedding") is False  # present but wrong bytes
