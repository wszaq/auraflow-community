# AuraFlow Community

## Overview

AuraFlow Community records meetings on an Apple Silicon Mac. It transcribes the audio on the device, drafts summaries with a local model, and exports Markdown to an Obsidian vault.

- Transcribe a microphone recording with Whisper.
- Summarize the transcript or ask questions about the meeting with a local Ollama model.
- Export the transcript and summary as separate Markdown files.

## Installation

The source preview requires an Apple Silicon Mac, Python 3.11, Node.js 22.12 or later, and [uv](https://docs.astral.sh/uv/). Install [Ollama](https://ollama.com/) for summaries and chat. Install FFmpeg for saved-file transcription and the synthetic demo.

Run these commands from the root of the source tree.

```sh
uv venv --python 3.11 backend/.venv
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt
npm --prefix app ci
```

Open Ollama, then download the default model. Skip this step if you only need transcription.

```sh
ollama pull qwen2.5:1.5b
```

Start the app.

```sh
npm --prefix app run dev
```

Community uses its own data folder at `~/Library/Application Support/AuraFlow Community/`. The app starts a backend on loopback. Model weights download separately and are subject to their own terms.

## Usage

1. Open **Preferences** and download **Whisper Base** in the model manager.
2. Select **Record** and grant microphone access when macOS asks.
3. Stop the recording. Give the meeting a title and open its transcript.
4. Select **Summarize**. Check any names, decisions, or commitments against the transcript.
5. Set an Obsidian vault in **Preferences**. Export the transcript or summary from the meeting.

Record with the participants' consent. Recordings and reports stay on the device by default. Leave the optional outbound webhook blank for local-only processing.

## Synthetic demo

[Sample recording](demo/community-garden.wav) · [Source script](demo/script.txt) · [Exported transcript](demo/example-output/transcript.md) · [Exported summary](demo/example-output/summary.md)

The demo uses generated speech for a fictional community garden meeting. It runs the saved WAV through Whisper, uses the default Ollama model for a summary, and exports both notes. It uses a temporary database and vault.

Download **Whisper Base** in the app first. With Ollama running and Qwen2.5 1.5B installed, run the demo from the source root. The output folder must be new.

```sh
backend/.venv/bin/python demo/run.py --output demo-output
```

## Layout

- [app](app) has the Electron and React desktop client.
- [backend](backend) has the FastAPI service, transcription engines, local summary pipeline, and exporter.
- [demo](demo) has the synthetic audio and its runner.

## Development

```sh
npm --prefix app run typecheck
npm --prefix app test
npm --prefix app run build
cd backend
.venv/bin/python -m pytest -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md) to submit changes. See [SECURITY.md](SECURITY.md) for private vulnerability reports.

## Status

This preview ships as source for Apple Silicon macOS. Run it from source to try the workflow. Android and Windows are planned as separate release targets.

## License

The Community source uses the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for reused code, fonts, and model terms. The default [Qwen2.5 1.5B model](https://ollama.com/library/qwen2.5:1.5b) uses Apache 2.0.
