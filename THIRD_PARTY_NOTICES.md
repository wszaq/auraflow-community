# Third-party notices

## Source and assets in this preview

| Component | Use | License |
| --- | --- | --- |
| [Whisper-Flow](https://github.com/dimastatz/whisper-flow) | Adapted streaming code in [whisper_engine.py](backend/auraflow/engines/whisper_engine.py) | [MIT](LICENSES/whisper-flow-MIT.txt) |
| [OpenWhispr](https://github.com/OpenWhispr/openwhispr) | Desktop shell patterns | [MIT](LICENSES/OpenWhispr-MIT.txt) |
| [Sora](https://github.com/sora-xor/sora-font) | Desktop font | [SIL OFL 1.1](LICENSES/OFL-Sora.txt) |
| [Chakra Petch](https://github.com/m4rc1e/Chakra-Petch) | Desktop font | [SIL OFL 1.1](LICENSES/OFL-ChakraPetch.txt) |

The demo speech uses Flite's built-in synthetic voice and the fictional text in [demo/script.txt](demo/script.txt).

## Runtime downloads

The source archive contains no model weights or third-party executables. Package managers install the dependencies listed in [package.json](app/package.json) and [requirements.txt](backend/requirements.txt). Model providers set the terms for model weights.

- **Default transcription:** [OpenAI Whisper](https://github.com/openai/whisper), including the Base weights, uses MIT.
- **Default summaries and chat:** [Qwen2.5 1.5B for Ollama](https://ollama.com/library/qwen2.5:1.5b) uses Apache 2.0. The optional GGUF catalog also points at the [Apache 2.0 Qwen2.5 1.5B GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/LICENSE).
- **Optional models:** Check the terms of each model you select. The app can connect to an Ollama installation with models you added yourself.
