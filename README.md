# 🐻 📊 Bear Whisper

**English** | [简体中文](README.zh-CN.md)

**Bear Whisper** is an enhanced multi-engine speech recognition and subtitle studio built upon [aadnk/whisper-webui](https://gitlab.com/aadnk/whisper-webui) (Apache License 2.0). It combines modern ASR backends, vocal isolation, neural VAD, multilingual word-level forced alignment, dual-backend speaker diarization, and full-context LLM subtitle proofreading/translation in a bilingual light/dark Gradio 5 WebUI with automatic hardware detection.

> **License & Attribution (Apache-2.0)**: Derived from [aadnk/whisper-webui](https://gitlab.com/aadnk/whisper-webui) and distributed under the [Apache License 2.0](LICENSE.md).  
> **Model Weights Notice**: No model weights are bundled in this repository; all models are downloaded on demand at runtime. Meta MMS forced-alignment weights (`mms-fa`, fetched via `torchaudio`) are licensed under CC-BY-NC 4.0 (non-commercial use). `pyannote-3.1` is a gated HuggingFace model requiring each user to accept its terms and supply a personal token.

---

## 🌟 Why Bear Whisper?

Compared with typical single-engine Whisper WebUIs and basic transcription scripts, **Bear Whisper** focuses on end-to-end subtitle quality, hardware efficiency, and zero-friction deployment:

- **Beyond a Single Engine**: Most tools lock you into Whisper alone. Bear Whisper unifies **5 distinct ASR families** (Faster-Whisper / OpenAI Whisper, Distil-Whisper, Qwen3-ASR, NVIDIA Parakeet-TDT v2/v3, and SenseVoice-Small) behind one consistent pipeline — pick non-autoregressive Parakeet to eliminate English/European hallucination loops, Qwen3-ASR for high-accuracy Chinese, or SenseVoice for 10–15x realtime CPU recognition without switching apps.
- **VRAM-Isolated Full Pipeline**: Heavy preprocessing stages (**BS-RoFormer / Mel-Band RoFormer** vocal isolation and **Meta MMS-FA** word-level forced alignment) run in isolated subprocesses that release 100% of GPU memory back to the OS before the next stage starts, allowing 6 GB GPUs to run the entire studio pipeline smoothly without OOM errors.
- **No Seek Drift & Smarter Segmentation**: Replaces repeated `ffmpeg -ss` seeking with a single-decode PCM `memmap` cache, paired with lightweight **TEN-VAD (ONNX)** and short-time energy-valley splitting for long continuous speech.
- **Dual-Backend Diarization + Clean Subtitles**: Supports both GPU `pyannote-3.1` and CPU `sherpa-onnx` diarization backends (default `auto` selects `pyannote-3.1` when a HuggingFace token is configured and `sherpa-onnx` otherwise), with word-level mid-segment speaker-turn splitting and clean SRT/VTT export that omits `(SPEAKER_XX)` prefixes by default while preserving full speaker metadata in JSON.
- **Context-Aware LLM Subtitle Refining (Not Just Line-by-Line MT)**: Sends timestamps along with either the **entire subtitle in one shot** or **batched rolling history** to any OpenAI-compatible API, enabling consistent terminology, smooth phrasing, bilingual output, and automatic removal of ASR repetition hallucinations and watermark spam — protected by SSE streaming, truncated-JSON salvage, and timeout circuit-breaking.
- **Truly Cross-Hardware Ready**: Automatically detects NVIDIA CUDA, AMD ROCm, Apple Silicon, or CPU and generates an optimal local config — seamlessly routing AMD ROCm GPUs to PyTorch-native acceleration instead of crashing on CUDA-only CTranslate2 backends — while exposing WebUI, CLI, and an OpenAI-compatible `/v1/audio/transcriptions` API from the same install.

---

## ✨ Key Features

- **🐻📊 Modern Bilingual WebUI (Gradio 5)**:
  - Instant **English / 中文** UI switching (including all scenario presets, labels, and stats);
  - **6 curated color themes** (Bear Amber, Ocean Blue, Forest Emerald, Violet Nebula, Rose Sakura, Monochrome Ink) × **Light / Dark mode** with `localStorage` persistence;
  - Live **📊 Stats & Hardware** panel showing detected accelerator, audio duration, segment count, character count, elapsed time, and real-time speedup (RTF);
  - **12 built-in scenario presets** plus persistent custom preset management (save, duplicate, delete; secrets are never persisted).
- **🎙️ Multi-Engine ASR Lineup (22 Models)**:
  - **Faster-Whisper / OpenAI Whisper**: `tiny`, `base`, `small`, `medium`, `large-v1..v3`, `large-v3-turbo`, `small.en`, `medium.en`
  - **Distil-Whisper (4–6x faster English)**: `distil-medium.en`, `distil-large-v3`, `distil-large-v3.5`
  - **Japanese-Specialized Whisper**: `kotoba-whisper-v2.0` (~6x faster SOTA Japanese), `kotoba-whisper-bilingual-v1.0` (JP↔EN bilingual), `anime-whisper` (fine-tuned for anime, VTuber & voice acting)
  - **Alibaba Qwen3-ASR**: `qwen3-asr-0.6b`, `qwen3-asr-1.7b` (downloads globally from HuggingFace by default; optional ModelScope mirror via `QWEN3_ASR_SOURCE=modelscope`)
  - **NVIDIA Parakeet-TDT (non-autoregressive, native word timestamps, virtually zero repetition loops)**: `parakeet-tdt-0.6b-v2` (English), `parakeet-tdt-0.6b-v3` (25 European languages)
  - **Alibaba SenseVoice-Small (ONNX CPU, 10–15x realtime)**: `sensevoice-small` (Chinese, Cantonese, English, Japanese, Korean)
- **✂️ Audio Preprocessing & Alignment Pipeline**:
  - **RoFormer Vocal Isolation / Denoising** (`mel-band-roformer`, `bs-roformer`, `mel-band-roformer-denoise`) running in an isolated subprocess so 100% of VRAM is reclaimed before ASR loads;
  - **TEN-VAD** (`sherpa-onnx`) + energy-valley splitting for >30s speech + single-decode PCM `memmap` cache;
  - **Meta MMS-FA** multilingual word-level forced alignment + **dual-backend speaker diarization** (`pyannote-3.1` GPU & `sherpa-onnx` CPU) with mid-segment speaker-turn splitting and optional clean SRT/VTT export without `(SPEAKER_XX)` tags.
- **🤖 Full-Context LLM Subtitle Post-Processing**:
  - Works with any OpenAI-compatible Chat Completions API (OpenAI, DeepSeek, Gemini, Ollama, vLLM, etc.);
  - Supports **proofread**, **translate**, and **bilingual** modes, plus standalone JSON/SRT post-processing without re-transcribing audio;
  - Automatically cleans ASR repetition hallucinations, phantom watermarks, and filler spam using timestamps;
  - Supports **one-shot full-subtitle processing** (`batch_size=0`) or **batched rolling history**, with SSE streaming, truncated-JSON salvage, and timeout circuit-breaking.
- **🚀 Automatic Hardware Detection & Cross-Platform Setup**:
  - Automatically detects **NVIDIA CUDA**, **AMD ROCm**, **Apple Silicon**, and **CPU** to generate an optimized `config.local.json5`. See the [Deployment Guide](DEPLOY.md) ([简体中文](DEPLOY.zh-CN.md)).

---

## 🚀 Quick Start

### Linux / WSL2 / macOS
```bash
./setup.sh        # Auto-detect hardware, install matching dependencies & generate config.local.json5
./start.sh        # Launch Bear Whisper WebUI (http://127.0.0.1:7860)
```

### Windows (PowerShell)
```powershell
.\setup.ps1
.\start.ps1
```

### Command-Line Interface (CLI)
```bash
./cli.sh --model large-v3-turbo --vad ten-vad-skip-gaps video.mp4
```

### Optional Configuration (`.env`)
Copy `.env.example` to `.env` (automatically created by `setup.sh` / `setup.ps1`, git-ignored):
- `HF_TOKEN`: Required only for `pyannote-3.1` speaker diarization;
- `WHISPER_WEBUI_LLM_BASE_URL` / `WHISPER_WEBUI_LLM_API_KEY` / `WHISPER_WEBUI_LLM_MODEL`: Custom OpenAI-compatible LLM post-processing endpoint;
- `QWEN3_ASR_SOURCE`: Defaults to `huggingface` (global); optionally set to `modelscope` for faster downloads in Mainland China.

## 📚 Documentation
- **[User Guide](USAGE.md)** ([简体中文](USAGE.zh-CN.md)) — WebUI walkthrough, model selection, presets, LLM post-processing, CLI, and OpenAI API
- **[Deployment Guide](DEPLOY.md)** ([简体中文](DEPLOY.zh-CN.md)) — Cross-platform setup for NVIDIA CUDA, AMD ROCm, Apple Silicon, and CPU

---

## 🙏 Acknowledgements

Bear Whisper stands on the shoulders of many outstanding open-source projects and research teams:

- **[aadnk/whisper-webui](https://gitlab.com/aadnk/whisper-webui)** — The original Whisper WebUI codebase and Apache-2.0 foundation from which Bear Whisper is derived.
- **[OpenAI Whisper](https://github.com/openai/whisper)**, **[SYSTRAN faster-whisper](https://github.com/SYSTRAN/faster-whisper)** & **[CTranslate2](https://github.com/OpenNMT/CTranslate2)** — Core multilingual speech recognition and high-speed inference engines.
- **[Distil-Whisper](https://github.com/huggingface/distil-whisper)**, **[Kotoba-Whisper](https://huggingface.co/kotoba-tech)** & **[Anime-Whisper](https://huggingface.co/litagin/anime-whisper)** — Specialized distilled English and Japanese Whisper models.
- **[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)** & **[FunAudioLLM SenseVoice](https://github.com/FunAudioLLM/SenseVoice)** — High-accuracy Chinese/multilingual and ultra-fast ONNX speech recognition models.
- **[NVIDIA NeMo Parakeet-TDT](https://huggingface.co/nvidia)** — Non-autoregressive English and 25-language European ASR models.
- **[k2-fsa / sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** & **[TEN-VAD](https://github.com/TEN-framework/ten-vad)** — Lightweight cross-platform ONNX runtime for VAD, ASR, and speaker diarization.
- **[audio-separator](https://github.com/nomadkaraoke/python-audio-separator)** & **RoFormer** — Mel-Band / BS-RoFormer vocal isolation and denoising.
- **[Meta MMS-FA (torchaudio)](https://pytorch.org/audio/)** & **[uroman](https://github.com/isi-nlp/uroman)** — Multilingual word-level forced alignment.
- **[pyannote.audio](https://github.com/pyannote/pyannote-audio)** — Neural speaker diarization.
- **[Gradio](https://github.com/gradio-app/gradio)**, **[yt-dlp](https://github.com/yt-dlp/yt-dlp)**, **[FFmpeg](https://ffmpeg.org/)**, and **[uv](https://github.com/astral-sh/uv)** — WebUI, media fetching, audio processing, and fast Python environment management.
