"""STT model catalog, on-disk detection, and background download jobs.

The two engines fetch models from different places:
  * Whisper  — one ``<model>.pt`` from OpenAI's CDN into ``~/.cache/whisper``.
  * Parakeet — a HuggingFace repo snapshot into the HF hub cache.

Both downloads otherwise happen *inline on the first Record* (``engine.load()`` in the
WS handler), which is a silent multi-GB hang. This module lets the UI show the catalog,
which models are already on disk, and a real progress bar by running the download in a
background thread that reports byte-level progress.

Detection (``is_downloaded``) is on the polled hot path, so it must stay cheap — it never
imports ``whisper`` (which would drag in torch). The download worker imports it lazily.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import urllib.request
from dataclasses import dataclass, field
from fnmatch import fnmatch as _fnmatch

logger = logging.getLogger(__name__)

_MiB = 1 << 20


@dataclass(frozen=True)
class ModelInfo:
    engine: str
    id: str
    label: str
    size_bytes: int  # approximate on-disk footprint, for display before download
    note: str = ""


# Curated catalog. Whisper models are the multilingual variants (the app handles PL/EN);
# sizes are the approximate on-disk ``.pt`` footprint. Parakeet ships one streaming model.
_CATALOG: tuple[ModelInfo, ...] = (
    ModelInfo("whisper", "tiny", "Tiny", 75 * _MiB, "Fastest, least accurate"),
    ModelInfo("whisper", "base", "Base", 139 * _MiB, "Good default"),
    ModelInfo("whisper", "small", "Small", 462 * _MiB, "More accurate"),
    ModelInfo("whisper", "medium", "Medium", 1457 * _MiB, "Slow, high accuracy"),
    ModelInfo("whisper", "large-v3", "Large v3", 2950 * _MiB, "Most accurate, slowest"),
    ModelInfo("whisper", "large-v3-turbo", "Large v3 Turbo", 1540 * _MiB, "Near-large, faster"),
    ModelInfo(
        "parakeet",
        "mlx-community/parakeet-tdt-0.6b-v3",
        "Parakeet TDT 0.6B v3",
        2300 * _MiB,
        "Multilingual, streaming (Apple Silicon)",
    ),
    # Post-stop re-transcription weights (mlx_whisper_transcribe.py) — id must match its REPO.
    ModelInfo(
        "mlx-whisper",
        "mlx-community/whisper-large-v3-turbo",
        "Large v3 Turbo (MLX)",
        1600 * _MiB,
        "Post-stop re-transcription, Apple Silicon",
    ),
    ModelInfo("faster-whisper", "base", "Base", 145 * _MiB, "Good default (CPU, int8)"),
    ModelInfo("faster-whisper", "small", "Small", 483 * _MiB, "More accurate (CPU, int8)"),
    ModelInfo("faster-whisper", "large-v3", "Large v3", 3094 * _MiB, "Most accurate, slowest (CPU, int8)"),
    ModelInfo("faster-whisper", "large-v3-turbo", "Large v3 Turbo", 1620 * _MiB, "Near-large, faster (CPU, int8)"),
)

# faster-whisper model id -> CTranslate2 HF repo (mirrors faster_whisper.utils._MODELS; pinned
# here so is_downloaded/_remove_from_disk can resolve the repo without importing faster_whisper).
_FASTER_WHISPER_REPOS: dict[str, str] = {
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
_FASTER_WHISPER_ALLOW_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]

# Local GGUF model catalog for the optional llama.cpp backend.
#
# ``revision`` and ``sha256`` are OPTIONAL per entry. Where present, the download pins that exact
# HF commit and rejects any file whose bytes don't match — see the gemma entry below for why that
# matters. An entry without them resolves ``main`` and is not hash-checked (legacy behaviour).
_LLM_MODELS: dict[str, dict] = {
    "qwen2.5-1.5b-instruct-q4_k_m": {
        "label": "Qwen2.5 1.5B Instruct (Q4_K_M)",
        "size": 941 * _MiB,
        "note": "Apache-2.0 local model for summaries and chat",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    },
    # RESTORED 2026-12-09. This entry was pulled on 2026-07-21 (9b4dfff) after llama-server
    # b9940 aborted on load with `GGML_ASSERT(id_to_token.size() == token_to_id.size())`
    # (duplicate vocab tokens), exit 0xC0000409 — blamed at the time on the binary. It wasn't.
    #
    #   2026-07-14  the kill-test (docs/plans/features-desktop.md, Phase 0 RESULT v3/v4) ran this
    #               model through the full structured-output path on b9940: every call returned
    #               schema-valid JSON. So b9940 loads a well-formed copy of this model.
    #   2026-07-15  Google pushed a chat-template metadata update that stripped a leading U+FEFF
    #               from six tokens, collapsing `//`, `<?` and `#` into duplicate vocab strings.
    #               That malformed file is what crashed — the assert fires on ANY duplicate-token
    #               GGUF and is still present upstream today (llama.cpp #25739; PR #24916, which
    #               would turn the abort into a clean error, is still open).
    #   2026-07-17  Google re-uploaded a corrected file (commit 4b4a2c1d).
    #   2026-07-21  we removed the entry — four days after the upstream fix.
    #
    # Hence the pins below: ``revision`` nails the corrected commit so a future metadata rewrite
    # can't silently swap the bytes under us again, and ``sha256`` makes a corrupt or substituted
    # download fail loudly instead of surfacing as an unexplained crash. Sizes seen in the wild:
    # 5154939136 (pre-07-15 original), 5154940864 (the broken 07-15 upload), 5154941280 (current).
    #
    # This is the only strong-tier model reachable on Windows (llm/prompts.py allowed_sections),
    # so it is what earns `decisions`/`risks`/`timeline` there. It is NOT the default: at ~4.8 GiB
    # it is nearly 2.5x the qwen download, so the user opts into it in Preferences.
    "gemma-4-e4b-it-qat-q4_0": {
        "label": "Gemma 4 E4B Instruct (QAT Q4_0)",
        "size": 4916 * _MiB,  # verified via HEAD on the pinned resolve URL: 5154941280 bytes
        "note": "Alternative bundled LLM — Google's official QAT GGUF, higher quality, larger footprint",
        "repo": "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "filename": "gemma-4-E4B_q4_0-it.gguf",
        "revision": "4b4a2c1d584be7264f87aac328a1bc739ce81b6c",
        "sha256": "676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee",
        "bytes": 5154941280,  # exact; `is_downloaded` rejects a stale broken copy on this
    },
}

_CATALOG += tuple(
    ModelInfo("llm", mid, spec["label"], spec["size"], spec["note"])
    for mid, spec in _LLM_MODELS.items()
)

# Speaker-diarization models (sherpa-onnx, public release URLs, no auth). BOTH are required
# to diarize. Stored under the AuraFlow data dir, not the whisper/HF caches. ``sha256`` pins the
# on-disk ONNX (for segmentation, the ONNX *extracted* from the .tar.bz2, not the archive) so a
# truncated/corrupt download is rejected instead of silently landing a file that later crashes
# sherpa with "Protobuf parsing failed" deep in the diarization worker.
_DIARIZATION_MODELS: dict[str, dict] = {
    "segmentation": {
        "label": "Speaker segmentation (pyannote 3.0)",
        "size": 6 * _MiB,
        "note": "Detects who-speaks-when",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        "filename": "segmentation.onnx",
        "archive_member": "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
        "sha256": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    },
    "embedding": {
        "label": "Speaker embedding (NeMo TitaNet, EN)",
        "size": 38 * _MiB,
        "note": "Distinguishes speakers (English)",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx",
        "filename": "embedding.onnx",
        "sha256": "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
    },
}

_CATALOG += tuple(
    ModelInfo("diarization", mid, spec["label"], spec["size"], spec["note"])
    for mid, spec in _DIARIZATION_MODELS.items()
)


def list_catalog() -> tuple[ModelInfo, ...]:
    return _CATALOG


def get_model(engine: str, model_id: str) -> ModelInfo | None:
    for m in _CATALOG:
        if m.engine == engine and m.id == model_id:
            return m
    return None


def engines_in_catalog() -> set[str]:
    return {m.engine for m in _CATALOG}


# ----------------------------------------------------------------------------- detection

def _whisper_root() -> str:
    default = os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(os.getenv("XDG_CACHE_HOME", default), "whisper")


def _diarization_root() -> str:
    from ..config import get_data_dir  # local import keeps this module import-light

    return os.path.join(str(get_data_dir()), "models", "diarization")


def _llm_root() -> str:
    from ..config import get_data_dir  # local import keeps this module import-light

    return os.path.join(str(get_data_dir()), "models", "llm")


def llm_model_path(model_id: str) -> str:
    """Absolute path to a downloaded LLM GGUF file (may not exist yet)."""
    return os.path.join(_llm_root(), _LLM_MODELS[model_id]["filename"])


def is_downloaded(engine: str, model_id: str) -> bool:
    """Is the model already on disk? Cheap enough for the polled catalog endpoint."""
    if engine == "whisper":
        # whisper saves each model as ``<root>/<model_id>.pt``.
        return os.path.isfile(os.path.join(_whisper_root(), f"{model_id}.pt"))
    if engine in ("parakeet", "mlx-whisper"):
        try:
            from huggingface_hub import try_to_load_from_cache

            # Both load via config.json (full HF-repo snapshot), so its presence = repo cached.
            return isinstance(try_to_load_from_cache(model_id, "config.json"), str)
        except Exception:
            return False
    if engine == "faster-whisper":
        repo_id = _FASTER_WHISPER_REPOS.get(model_id)
        if not repo_id:
            return False
        try:
            from huggingface_hub import try_to_load_from_cache

            return isinstance(try_to_load_from_cache(repo_id, "model.bin"), str)
        except Exception:
            return False
    if engine == "diarization":
        spec = _DIARIZATION_MODELS.get(model_id)
        return bool(spec) and os.path.isfile(os.path.join(_diarization_root(), spec["filename"]))
    if engine == "llm":
        if model_id not in _LLM_MODELS:
            return False
        path = llm_model_path(model_id)
        if not os.path.isfile(path):
            return False
        # A byte count, where the entry pins one. Existence alone is not enough: the file that
        # cost us the gemma entry for five months is still sitting in Windows data dirs (both
        # local installs) at 5154940864 bytes, and it would otherwise read as
        # downloaded and abort llama-server on load exactly as before. Cheap enough for the
        # catalog poll — a stat, not a hash. The pre-07-15 good file (5154939136) also fails
        # this and re-downloads, which is the right trade for a file we cannot tell apart
        # without hashing 5 GB.
        expected = _LLM_MODELS[model_id].get("bytes")
        if expected is not None:
            try:
                return os.path.getsize(path) == expected
            except OSError:
                return False
        return True
    return False


def diarization_model_path(model_id: str) -> str:
    """Absolute path to a diarization model's ONNX file (may not exist yet)."""
    return os.path.join(_diarization_root(), _DIARIZATION_MODELS[model_id]["filename"])


def diarization_ready() -> bool:
    """True once every required diarization model is on disk."""
    return all(is_downloaded("diarization", mid) for mid in _DIARIZATION_MODELS)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_MiB), b""):
            h.update(chunk)
    return h.hexdigest()


def diarization_model_intact(model_id: str) -> bool:
    """True if the model is on disk AND its bytes match the pinned sha256.

    Unlike ``is_downloaded`` (a cheap existence check on the polled catalog hot path), this
    hashes the whole file — so call it only on explicit user actions (e.g. the diarize
    trigger), never in the catalog loop. A present-but-corrupt file returns ``False``."""
    spec = _DIARIZATION_MODELS.get(model_id)
    if not spec:
        return False
    path = os.path.join(_diarization_root(), spec["filename"])
    if not os.path.isfile(path):
        return False
    expected = spec.get("sha256")
    if not expected:
        return True  # nothing pinned to check against
    try:
        return _sha256_file(path) == expected
    except OSError:
        return False


# --------------------------------------------------------------------------- download jobs

class _Cancelled(Exception):
    """Raised inside a download worker when the user cancels."""


@dataclass
class _Job:
    engine: str
    model_id: str
    total_bytes: int = 0
    downloaded_bytes: int = 0
    status: str = "downloading"  # downloading | done | error | cancelled
    error: str = ""
    cancel: threading.Event = field(default_factory=threading.Event)


_jobs: dict[tuple[str, str], _Job] = {}
_lock = threading.Lock()


def _state(job: _Job) -> dict:
    progress = min(1.0, job.downloaded_bytes / job.total_bytes) if job.total_bytes > 0 else 0.0
    return {
        "status": job.status,
        "downloaded_bytes": job.downloaded_bytes,
        "total_bytes": job.total_bytes,
        "progress": progress,
        "error": job.error,
    }


def get_job_state(engine: str, model_id: str) -> dict | None:
    job = _jobs.get((engine, model_id))
    return _state(job) if job else None


def start_download(engine: str, model_id: str) -> dict:
    """Start (or rejoin) a background download. Raises KeyError if not in the catalog."""
    if get_model(engine, model_id) is None:
        raise KeyError(f"unknown model {engine}:{model_id}")

    with _lock:
        existing = _jobs.get((engine, model_id))
        if existing and existing.status == "downloading":
            return _state(existing)
        if is_downloaded(engine, model_id):
            return {"status": "done", "downloaded_bytes": 0, "total_bytes": 0, "progress": 1.0, "error": ""}
        job = _Job(engine=engine, model_id=model_id)
        _jobs[(engine, model_id)] = job

    def run() -> None:
        try:
            if engine == "whisper":
                _download_whisper(job)
            elif engine in ("parakeet", "mlx-whisper"):
                _download_parakeet(job)  # generic full-repo HF snapshot by model_id
            elif engine == "faster-whisper":
                _download_faster_whisper(job)
            elif engine == "diarization":
                _download_diarization(job)
            elif engine == "llm":
                _download_gguf(job)
            job.status = "done"
        except _Cancelled:
            job.status = "cancelled"
        except Exception as exc:  # surface to the UI instead of dying silently
            logger.exception("model download failed: %s:%s", engine, model_id)
            job.status, job.error = "error", str(exc)

    threading.Thread(target=run, name=f"dl-{engine}-{model_id}", daemon=True).start()
    return _state(job)


def cancel_download(engine: str, model_id: str) -> dict:
    job = _jobs.get((engine, model_id))
    if job and job.status == "downloading":
        job.cancel.set()
    return _state(job) if job else {"status": "idle", "downloaded_bytes": 0, "total_bytes": 0, "progress": 0.0, "error": ""}


def delete_model(engine: str, model_id: str) -> bool:
    """Remove a downloaded model from disk to reclaim space. Returns True if something was
    removed (False if it wasn't on disk). Raises KeyError if not in the catalog, or
    RuntimeError if a download for it is still in flight."""
    if get_model(engine, model_id) is None:
        raise KeyError(f"unknown model {engine}:{model_id}")
    with _lock:
        job = _jobs.get((engine, model_id))
        if job and job.status == "downloading":
            raise RuntimeError("model is downloading — cancel the download first")
        _jobs.pop((engine, model_id), None)  # clear any stale done/error/cancelled state
    return _remove_from_disk(engine, model_id)


def _remove_file(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False


def _remove_from_disk(engine: str, model_id: str) -> bool:
    if engine == "whisper":
        return _remove_file(os.path.join(_whisper_root(), f"{model_id}.pt"))
    if engine == "diarization":
        spec = _DIARIZATION_MODELS.get(model_id)
        return bool(spec) and _remove_file(os.path.join(_diarization_root(), spec["filename"]))
    if engine in ("parakeet", "faster-whisper", "mlx-whisper"):
        # All live as a HF hub snapshot (blobs + refs + snapshot symlinks). Removing the
        # snapshot dir alone would orphan blobs, so delete the whole repo's revisions cleanly.
        repo_id = _FASTER_WHISPER_REPOS.get(model_id, model_id) if engine == "faster-whisper" else model_id
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
        revisions = [
            rev.commit_hash
            for repo in cache.repos
            if repo.repo_id == repo_id
            for rev in repo.revisions
        ]
        if not revisions:
            return False
        cache.delete_revisions(*revisions).execute()
        return True
    if engine == "llm":
        spec = _LLM_MODELS.get(model_id)
        return bool(spec) and _remove_file(os.path.join(_llm_root(), spec["filename"]))
    return False


def _download_whisper(job: _Job) -> None:
    import whisper  # lazy: imports torch

    url = whisper._MODELS[job.model_id]
    expected_sha256 = url.split("/")[-2]
    root = _whisper_root()
    os.makedirs(root, exist_ok=True)
    target = os.path.join(root, os.path.basename(url))
    tmp = target + ".part"

    sha = hashlib.sha256()
    with urllib.request.urlopen(url) as src:  # noqa: S310 — fixed OpenAI CDN URL from whisper
        job.total_bytes = int(src.headers.get("Content-Length") or 0)
        with open(tmp, "wb") as out:
            while True:
                if job.cancel.is_set():
                    raise _Cancelled()
                buf = src.read(1 << 16)
                if not buf:
                    break
                out.write(buf)
                sha.update(buf)
                job.downloaded_bytes += len(buf)

    if expected_sha256 and sha.hexdigest() != expected_sha256:
        os.remove(tmp)
        raise RuntimeError("checksum mismatch — download corrupted")
    os.replace(tmp, target)


def _download_diarization(job: _Job) -> None:
    spec = _DIARIZATION_MODELS[job.model_id]
    root = _diarization_root()
    os.makedirs(root, exist_ok=True)
    target = os.path.join(root, spec["filename"])
    tmp = target + ".part"

    with urllib.request.urlopen(spec["url"]) as src:  # noqa: S310 — fixed k2-fsa release URL
        job.total_bytes = int(src.headers.get("Content-Length") or 0)
        with open(tmp, "wb") as out:
            while True:
                if job.cancel.is_set():
                    raise _Cancelled()
                buf = src.read(1 << 16)
                if not buf:
                    break
                out.write(buf)
                job.downloaded_bytes += len(buf)

    member = spec.get("archive_member")
    if member:
        # The segmentation model ships as a .tar.bz2; pull just the ONNX out of it.
        import tarfile

        with tarfile.open(tmp, "r:bz2") as tf:
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"{member} not found in downloaded archive")
            with open(target, "wb") as out:
                out.write(extracted.read())
        os.remove(tmp)
    else:
        os.replace(tmp, target)

    # Verify the landed ONNX against the pinned hash. A flaky network can truncate the raw
    # download (urllib doesn't always raise), and an unchecked file only fails much later with
    # sherpa's cryptic "Protobuf parsing failed". Reject it here so the UI reports a clean
    # download error and the user just retries. Mirrors _download_whisper's checksum guard.
    expected = spec.get("sha256")
    if expected and _sha256_file(target) != expected:
        os.remove(target)
        raise RuntimeError("checksum mismatch — download corrupted")


def _hf_snapshot_bytes(repo_id: str) -> int:
    """Bytes of ``repo_id`` currently materialised in the HuggingFace hub cache.

    Sums every *non-symlink* regular file under the repo's cache folder — blob objects,
    snapshot copies, and in-flight ``*.incomplete`` temp files — while skipping symlinks so
    each file is counted exactly once. That holds in both cache layouts: the classic one
    (real bytes in ``blobs/``, ``snapshots/`` are symlinks) and the Windows no-symlink
    degraded mode (``blobs/`` is empty, the real copy lives in ``snapshots/``). Used to drive
    download progress from real disk state — see ``_download_faster_whisper`` for why."""
    from huggingface_hub import constants

    folder = os.path.join(constants.HF_HUB_CACHE, "models--" + repo_id.replace("/", "--"))
    total = 0
    for dirpath, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                if os.path.islink(path):
                    continue
                total += os.path.getsize(path)
            except OSError:
                pass
    return total


def _make_hf_snapshot_cancelable() -> None:
    """Route snapshot_download through the classic per-chunk HTTP path so an in-flight download
    can actually be cancelled.

    huggingface_hub's Xet backend (``hf_xet``, enabled by default in hub 1.x) streams bytes
    through a Rust reconstructor that never calls ``tqdm.update()``, so the ``_CancelTqdm`` hooks
    below never observe a cancel and the download runs to completion — the "Cancel does nothing"
    bug. Disabling Xet forces ``http_get``, which calls ``progress.update()`` once per chunk;
    raising ``_Cancelled`` there aborts the transfer and closes the socket. Both constants are
    read at call time (by ``is_xet_available()`` and ``http_get``), so setting them here takes
    effect for the very next ``snapshot_download``. The smaller chunk bounds cancel latency to
    roughly one chunk's worth of bytes. Classic HTTP is always available as the fallback for a
    Xet repo, and mirrors how whisper/diarization/GGUF already download (plain urllib)."""
    from huggingface_hub import constants

    constants.HF_HUB_DISABLE_XET = True
    constants.DOWNLOAD_CHUNK_SIZE = 1 << 20  # 1 MiB


def _download_faster_whisper(job: _Job) -> None:
    from huggingface_hub import HfApi, snapshot_download
    from tqdm.auto import tqdm as _tqdm

    _make_hf_snapshot_cancelable()
    repo_id = _FASTER_WHISPER_REPOS[job.model_id]

    try:  # total size for the progress bar; falls back to indeterminate if unavailable
        info = HfApi().model_info(repo_id, files_metadata=True)
        job.total_bytes = sum(
            s.size
            for s in info.siblings
            if s.size and any(_fnmatch(s.rfilename, pat) for pat in _FASTER_WHISPER_ALLOW_PATTERNS)
        )
    except Exception:
        job.total_bytes = 0

    # Progress is polled from real on-disk bytes, NOT scraped from tqdm. huggingface_hub's
    # progress model is version-dependent: older builds emit one ``unit='B'`` bar per file,
    # but 1.x / Xet emit overlapping "Downloading" + "Reconstructing" byte bars. Summing every
    # byte-unit update (as this used to) double-counted, so the UI hit 100% at the true halfway
    # point and then froze there for the rest of the transfer — the "stale percent" bug. The
    # tqdm subclass below now only wires cancellation into snapshot_download (which has no
    # cancel API of its own); a poller thread reports the real materialised byte count.
    class _CancelTqdm(_tqdm):
        def update(self, n: int = 1):
            if job.cancel.is_set():
                raise _Cancelled()
            return super().update(n)

    stop = threading.Event()

    def _poll() -> None:
        while not stop.is_set():
            job.downloaded_bytes = _hf_snapshot_bytes(repo_id)
            stop.wait(0.5)

    poller = threading.Thread(target=_poll, name=f"dlpoll-{job.model_id}", daemon=True)
    poller.start()
    try:
        snapshot_download(repo_id, allow_patterns=_FASTER_WHISPER_ALLOW_PATTERNS, tqdm_class=_CancelTqdm)
    finally:
        stop.set()
        job.downloaded_bytes = _hf_snapshot_bytes(repo_id)  # settle to the final on-disk size


def _download_gguf(job: _Job) -> None:
    spec = _LLM_MODELS[job.model_id]
    revision = spec.get("revision") or "main"
    url = f"https://huggingface.co/{spec['repo']}/resolve/{revision}/{spec['filename']}"
    root = _llm_root()
    os.makedirs(root, exist_ok=True)
    target = os.path.join(root, spec["filename"])
    tmp = target + ".part"
    expected = spec.get("sha256")
    sha = hashlib.sha256()

    with urllib.request.urlopen(url) as src:  # noqa: S310 — fixed HF resolve URL from the catalog
        job.total_bytes = int(src.headers.get("Content-Length") or 0)
        with open(tmp, "wb") as out:
            while True:
                if job.cancel.is_set():
                    raise _Cancelled()
                buf = src.read(1 << 16)
                if not buf:
                    break
                out.write(buf)
                sha.update(buf)
                job.downloaded_bytes += len(buf)

    # Verify BEFORE the rename, so a bad download never lands at the final path. An interrupted
    # GGUF renamed into place has bitten this project before (a 188 MB stub of the 2.1 GB qwen
    # file in an earlier build), and a silently-swapped upstream file is what cost
    # us the gemma entry for five months.
    if expected and sha.hexdigest() != expected:
        os.remove(tmp)
        raise RuntimeError("checksum mismatch — download corrupted")

    os.replace(tmp, target)


def _download_parakeet(job: _Job) -> None:
    from huggingface_hub import HfApi, snapshot_download
    from tqdm.auto import tqdm as _tqdm

    _make_hf_snapshot_cancelable()
    try:  # total size for the progress bar; falls back to indeterminate if unavailable
        info = HfApi().model_info(job.model_id, files_metadata=True)
        job.total_bytes = sum(s.size for s in info.siblings if s.size)
    except Exception:
        job.total_bytes = 0

    class _ProgressTqdm(_tqdm):
        # snapshot_download makes one tqdm per file; sum byte-unit updates for an aggregate.
        def update(self, n: int = 1):
            if job.cancel.is_set():
                raise _Cancelled()
            if self.unit == "B":
                job.downloaded_bytes += n
            return super().update(n)

    snapshot_download(job.model_id, tqdm_class=_ProgressTqdm)
