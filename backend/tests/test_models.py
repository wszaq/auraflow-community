import hashlib
import os
import sys
import urllib.request

import pytest
from starlette.testclient import TestClient

import auraflow.api.models as api_models
from auraflow.app import app
from auraflow.config import Settings
from auraflow.engines import models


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


def test_catalog_shape() -> None:
    assert models.engines_in_catalog() == {"whisper", "faster-whisper", "parakeet", "diarization", "llm", "mlx-whisper"}
    assert models.get_model("whisper", "base") is not None
    assert models.get_model("whisper", "does-not-exist") is None
    for m in models.list_catalog():
        assert (
            m.engine in {"whisper", "faster-whisper", "parakeet", "diarization", "llm", "mlx-whisper"}
            and m.id
            and m.label
            and m.size_bytes > 0
        )


def test_gemma_4_e4b_restored_to_llm_catalog() -> None:
    # Restored 2026-12-09: the 2026-07-21 removal blamed llama-server b9940, but the crash came
    # from a malformed upstream GGUF that Google corrected on 2026-07-17. It is the only
    # strong-tier model reachable on Windows, so losing it silently costs decisions/risks/timeline.
    assert models.get_model("llm", "gemma-4-e4b-it-qat-q4_0") is not None
    assert models.get_model("llm", "qwen2.5-1.5b-instruct-q4_k_m") is not None
    assert sorted(m.id for m in models.list_catalog() if m.engine == "llm") == [
        "gemma-4-e4b-it-qat-q4_0",
        "qwen2.5-1.5b-instruct-q4_k_m",
    ]


def test_gemma_entry_pins_revision_and_hash() -> None:
    # The pins are the fix for the root cause: an unpinned `main` let an upstream metadata rewrite
    # swap the bytes under us, and with no hash the result surfaced as an unexplained crash.
    spec = models._LLM_MODELS["gemma-4-e4b-it-qat-q4_0"]
    assert spec["revision"] == "4b4a2c1d584be7264f87aac328a1bc739ce81b6c"
    assert spec["sha256"] == "676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee"


def test_is_downloaded_rejects_a_stale_wrong_size_gguf(tmp_path, monkeypatch) -> None:
    """The regression that made the restore necessary: the broken 2026-07-15 gemma file is still
    on disk in Windows data dirs at 5154940864 bytes. Existence alone would report it as ready
    and abort llama-server on load, exactly as before. The byte pin is what catches it."""
    monkeypatch.setattr(models, "_llm_root", lambda: str(tmp_path))
    path = tmp_path / models._LLM_MODELS["gemma-4-e4b-it-qat-q4_0"]["filename"]
    expected = models._LLM_MODELS["gemma-4-e4b-it-qat-q4_0"]["bytes"]
    monkeypatch.setitem(
        models._LLM_MODELS,
        "gemma-4-e4b-it-qat-q4_0",
        {**models._LLM_MODELS["gemma-4-e4b-it-qat-q4_0"], "bytes": 16},
    )

    path.write_bytes(b"x" * 15)  # one byte short, as a truncated or superseded file would be
    assert models.is_downloaded("llm", "gemma-4-e4b-it-qat-q4_0") is False

    path.write_bytes(b"x" * 16)
    assert models.is_downloaded("llm", "gemma-4-e4b-it-qat-q4_0") is True
    assert expected == 5154941280  # the real pin, not the shrunken test value


def test_is_downloaded_skips_the_size_check_without_a_pin(tmp_path, monkeypatch) -> None:
    """qwen declares no `bytes`, so it keeps the plain existence check."""
    monkeypatch.setattr(models, "_llm_root", lambda: str(tmp_path))
    assert "bytes" not in models._LLM_MODELS["qwen2.5-1.5b-instruct-q4_k_m"]
    (tmp_path / models._LLM_MODELS["qwen2.5-1.5b-instruct-q4_k_m"]["filename"]).write_bytes(b"tiny")
    assert models.is_downloaded("llm", "qwen2.5-1.5b-instruct-q4_k_m") is True


def test_gguf_download_pins_the_revision_in_the_url(tmp_path, monkeypatch) -> None:
    """An entry carrying `revision` must resolve that commit, never `main` — that is what stops a
    future upstream metadata rewrite from silently changing the bytes again."""
    monkeypatch.setattr(models, "_llm_root", lambda: str(tmp_path))
    payload = b"pretend-gguf-bytes" * 512
    seen: list[str] = []

    def _fake_urlopen(url: str) -> _FakeResp:
        seen.append(url)
        return _FakeResp(payload)

    monkeypatch.setitem(
        models._LLM_MODELS,
        "gemma-4-e4b-it-qat-q4_0",
        {
            **models._LLM_MODELS["gemma-4-e4b-it-qat-q4_0"],
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        },
    )
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    models._download_gguf(models._Job(engine="llm", model_id="gemma-4-e4b-it-qat-q4_0"))
    assert "/resolve/4b4a2c1d584be7264f87aac328a1bc739ce81b6c/" in seen[0]
    assert "/resolve/main/" not in seen[0]
    assert models.is_downloaded("llm", "gemma-4-e4b-it-qat-q4_0") is True


def test_gguf_download_rejects_hash_mismatch(tmp_path, monkeypatch) -> None:
    """A GGUF whose bytes don't match the pin is discarded instead of landing at the final path.
    Both failure modes this guards have happened: a truncated qwen download renamed into place on
    a local install, and the malformed upstream Gemma upload."""
    monkeypatch.setattr(models, "_llm_root", lambda: str(tmp_path))
    monkeypatch.setattr(urllib.request, "urlopen", lambda url: _FakeResp(b"truncated-garbage"))

    with pytest.raises(RuntimeError, match="corrupted"):
        models._download_gguf(models._Job(engine="llm", model_id="gemma-4-e4b-it-qat-q4_0"))
    assert models.is_downloaded("llm", "gemma-4-e4b-it-qat-q4_0") is False
    assert list(tmp_path.iterdir()) == []  # no .part left behind


def test_gguf_download_without_pins_still_uses_main(tmp_path, monkeypatch) -> None:
    """The pins are opt-in per entry: qwen declares neither, so it keeps the legacy behaviour."""
    monkeypatch.setattr(models, "_llm_root", lambda: str(tmp_path))
    seen: list[str] = []

    def _fake_urlopen(url: str) -> _FakeResp:
        seen.append(url)
        return _FakeResp(b"anything-goes")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    models._download_gguf(models._Job(engine="llm", model_id="qwen2.5-1.5b-instruct-q4_k_m"))
    assert "/resolve/main/" in seen[0]
    assert models.is_downloaded("llm", "qwen2.5-1.5b-instruct-q4_k_m") is True


def test_mlx_whisper_catalog_and_detection(monkeypatch) -> None:
    from auraflow.engines import mlx_whisper_transcribe as mlx

    # Catalog id must stay in sync with the module's REPO constant.
    assert models.get_model(mlx.ENGINE, mlx.REPO) is not None
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache",
        lambda repo, f: "/cache/config.json" if repo == mlx.REPO else None,
    )
    assert models.is_downloaded(mlx.ENGINE, mlx.REPO) is True


def test_models_endpoint_exposes_retranscribe_group() -> None:
    body = TestClient(app).get("/models").json()
    assert "retranscribe" in body
    if sys.platform == "darwin":  # MLX/Metal-only; empty off darwin
        ids = {row["id"] for row in body["retranscribe"]}
        assert "mlx-community/whisper-large-v3-turbo" in ids
    else:
        assert body["retranscribe"] == []


def test_whisper_detection_uses_cache_path(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(models, "_whisper_root", lambda: str(tmp_path))
    assert models.is_downloaded("whisper", "base") is False
    (tmp_path / "base.pt").write_bytes(b"stub")
    assert models.is_downloaded("whisper", "base") is True


def test_models_endpoint_shape() -> None:
    body = TestClient(app).get("/models").json()
    engines = {e["engine"]: e for e in body["engines"]}
    # faster-whisper is the one STT engine registered on every platform (whisper/parakeet are
    # macOS-only, per registry.available()).
    assert "faster-whisper" in engines
    row = engines["faster-whisper"]["models"][0]
    assert set(row) >= {"id", "label", "size_bytes", "downloaded", "downloading", "progress"}
    assert isinstance(row["downloaded"], bool) and isinstance(row["progress"], float)


def test_download_unknown_model_is_404() -> None:
    res = TestClient(app).post("/models/download", json={"engine": "whisper", "model_id": "nope"})
    assert res.status_code == 404


def test_cancel_with_no_job_is_idle() -> None:
    res = TestClient(app).post("/models/cancel", json={"engine": "whisper", "model_id": "tiny"})
    assert res.json()["status"] in {"idle", "downloading", "done", "cancelled", "error"}


def test_delete_whisper_model_removes_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(models, "_whisper_root", lambda: str(tmp_path))
    (tmp_path / "base.pt").write_bytes(b"stub")
    assert models.is_downloaded("whisper", "base") is True
    assert models.delete_model("whisper", "base") is True
    assert models.is_downloaded("whisper", "base") is False
    # Deleting again is a no-op (nothing on disk), not an error.
    assert models.delete_model("whisper", "base") is False


def test_delete_diarization_model_removes_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(models, "_diarization_root", lambda: str(tmp_path))
    path = tmp_path / "segmentation.onnx"
    path.write_bytes(b"stub")
    assert models.is_downloaded("diarization", "segmentation") is True
    assert models.delete_model("diarization", "segmentation") is True
    assert not path.exists()


def test_delete_unknown_model_raises_keyerror() -> None:
    try:
        models.delete_model("whisper", "nope")
        assert False, "expected KeyError"
    except KeyError:
        pass


def test_delete_while_downloading_is_409() -> None:
    job = models._Job(engine="whisper", model_id="tiny", status="downloading")
    models._jobs[("whisper", "tiny")] = job
    try:
        res = TestClient(app).post("/models/delete", json={"engine": "whisper", "model_id": "tiny"})
        assert res.status_code == 409
    finally:
        models._jobs.pop(("whisper", "tiny"), None)


def test_delete_endpoint_unknown_is_404() -> None:
    res = TestClient(app).post("/models/delete", json={"engine": "whisper", "model_id": "nope"})
    assert res.status_code == 404


def test_offline_ready_when_all_required_present(monkeypatch) -> None:
    monkeypatch.setattr(api_models, "load_settings", lambda: Settings(default_engine="whisper", whisper_model="base", llm_backend="ollama"))
    monkeypatch.setattr(models, "is_downloaded", lambda *a, **k: True)
    body = TestClient(app).get("/models/offline-ready").json()
    assert body["offline_ready"] is True
    assert body["missing"] == []
    assert body["required"] == [{"engine": "whisper", "id": "base", "label": "Base"}]


def test_offline_ready_stt_model_missing(monkeypatch) -> None:
    monkeypatch.setattr(api_models, "load_settings", lambda: Settings(default_engine="whisper", whisper_model="base", llm_backend="ollama"))
    monkeypatch.setattr(models, "is_downloaded", lambda *a, **k: False)
    body = TestClient(app).get("/models/offline-ready").json()
    assert body["offline_ready"] is False
    assert body["missing"] == [{"engine": "whisper", "id": "base", "label": "Base"}]


def test_offline_ready_llamacpp_includes_llm_in_required(monkeypatch) -> None:
    monkeypatch.setattr(
        api_models,
        "load_settings",
        lambda: Settings(default_engine="faster-whisper", faster_whisper_model="base", llm_backend="llamacpp", llm_model_id="qwen2.5-1.5b-instruct-q4_k_m"),
    )
    monkeypatch.setattr(models, "is_downloaded", lambda engine, model_id: engine != "llm")
    body = TestClient(app).get("/models/offline-ready").json()
    assert {"engine": "faster-whisper", "id": "base"}.items() <= body["required"][0].items()
    assert {"engine": "llm", "id": "qwen2.5-1.5b-instruct-q4_k_m"}.items() <= body["required"][1].items()
    assert body["offline_ready"] is False
    assert body["missing"] == [
        {"engine": "llm", "id": "qwen2.5-1.5b-instruct-q4_k_m", "label": "Qwen2.5 1.5B Instruct (Q4_K_M)"}
    ]


def test_offline_ready_ollama_excludes_llm_from_required(monkeypatch) -> None:
    monkeypatch.setattr(
        api_models,
        "load_settings",
        lambda: Settings(default_engine="faster-whisper", faster_whisper_model="base", llm_backend="ollama"),
    )
    monkeypatch.setattr(models, "is_downloaded", lambda *a, **k: True)
    body = TestClient(app).get("/models/offline-ready").json()
    engines = {r["engine"] for r in body["required"]}
    assert "llm" not in engines
    assert body["offline_ready"] is True


def test_hf_snapshot_bytes_sums_real_files_and_skips_symlinks(tmp_path, monkeypatch) -> None:
    # Drives faster-whisper download progress off real disk bytes (see _download_faster_whisper).
    # Must sum every non-symlink file (blobs, snapshot copies, in-flight *.incomplete) and count
    # each byte exactly once — never double-counting a symlink that mirrors a blob.
    import huggingface_hub.constants as hf_constants

    cache = tmp_path / "hub"
    repo = cache / "models--Systran--faster-whisper-base"
    (repo / "blobs").mkdir(parents=True)
    (repo / "snapshots" / "abc").mkdir(parents=True)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))

    (repo / "blobs" / "deadbeef").write_bytes(b"x" * 1000)
    (repo / "snapshots" / "abc" / "model.bin").write_bytes(b"y" * 500)
    (repo / "blobs" / "cafef00d.incomplete").write_bytes(b"z" * 250)  # partial download counts

    try:  # symlink is skipped, not double-counted (best effort — unsupported on some Windows)
        os.symlink(repo / "blobs" / "deadbeef", repo / "snapshots" / "abc" / "linked.bin")
    except (OSError, NotImplementedError):
        pass

    assert models._hf_snapshot_bytes("Systran/faster-whisper-base") == 1750
    # a repo with no cache folder yet reports 0 rather than raising
    assert models._hf_snapshot_bytes("Systran/faster-whisper-does-not-exist") == 0
