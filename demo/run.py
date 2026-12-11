"""Run the synthetic meeting through the local backend.

Usage: python demo/run.py --output /path/to/empty-output [--ollama-host URL]
Exit 0 on success. Exit 2 for invalid arguments. Exit 1 if a pipeline step fails.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient
from auraflow.app import app
from auraflow.config import DEFAULT_OLLAMA_MODEL, meeting_audio_path
from auraflow.jobs import coordinator


def api(response):
    response.raise_for_status()
    return response.json()


def run(output: Path, ollama_host: str) -> None:
    with tempfile.TemporaryDirectory(prefix="auraflow-community-demo-") as workdir:
        os.environ["AURAFLOW_DATA_DIR"] = str(Path(workdir) / "data")
        vault = Path(workdir) / "vault"
        vault.mkdir()
        (vault / ".obsidian").mkdir()
        with TestClient(app) as client:
            settings = api(client.get("/config"))
            assert settings["ollama_model"] == DEFAULT_OLLAMA_MODEL
            api(client.patch("/config", json={
                "llm_backend": "ollama",
                "ollama_host": ollama_host,
                "obsidian_vault_path": str(vault),
                "summary_language": "en",
                "auto_summarize": False,
            }))
            meeting = api(client.post("/meetings", json={
                "title": "Community Garden Demo", "engine": settings["default_engine"],
            }))
            route = f"/meetings/{meeting['id']}"
            shutil.copyfile(ROOT / "demo" / "community-garden.wav", meeting_audio_path(meeting["id"]))

            api(client.post(route + "/transcribe"))
            assert coordinator.wait_until_idle(120), "transcription did not finish in time"
            decoded = api(client.get(route))
            text = " ".join(segment["text"] for segment in decoded["segments"]).casefold()
            assert decoded["transcribe_status"] == "done" and "greenhouse" in text and "saturday" in text, decoded

            api(client.post(route + "/summary", json={"template": "general"}))
            assert coordinator.wait_until_idle(360), "summary did not finish in time"
            summary = api(client.get(route + "/summary"))
            assert summary["model"] == DEFAULT_OLLAMA_MODEL and summary["summary"].strip()

            exported = [Path(p) for p in api(client.post(route + "/export/obsidian"))["paths"]]
            assert len(exported) == 2 and all(path.resolve().is_relative_to(vault.resolve()) for path in exported)
            output.mkdir()
            for source, name in zip(exported, ("transcript.md", "summary.md"), strict=True):
                shutil.copyfile(source, output / name)

    print(f"PASS: synthetic WAV to transcript, {DEFAULT_OLLAMA_MODEL} summary, and two Markdown exports.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two Markdown files")
    args = parser.parse_args()
    host = urlparse(args.ollama_host)
    if host.scheme != "http" or host.hostname not in {"127.0.0.1", "localhost", "::1"} or host.username is not None:
        parser.error("--ollama-host must be a local HTTP endpoint")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new directory with an existing parent")
    run(args.output.resolve(), args.ollama_host)
