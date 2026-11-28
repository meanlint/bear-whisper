# 🐻 📊 Bear Whisper — Cross-Platform Deployment Guide

**English** | [简体中文](DEPLOY.zh-CN.md)

Bear Whisper includes built-in **automatic hardware detection and configuration optimization**, enabling one-command deployment across different platforms:
- **NVIDIA GPU (Linux / Windows / WSL2 + CUDA 12.4)**: automatically selects `faster-whisper` with `float16`, `int8_float16`, or `int8` based on VRAM;
- **AMD GPU (Linux / WSL2 + ROCm 6.2)**: automatically configures PyTorch native `whisper` (ROCm FP16) + `Qwen3-ASR` (BF16) and applies ROCm architecture compatibility hints when needed;
- **Apple Silicon / General CPU**: automatically enables `faster-whisper int8`, `Parakeet-TDT`, and `SenseVoice-Small` (ONNX).

---

## 1. One-Command Setup

### Linux / WSL2 / macOS
```bash
chmod +x setup.sh start.sh cli.sh
./setup.sh        # Auto-detect hardware -> install matching dependencies -> generate config.local.json5
./start.sh        # Launch Bear Whisper WebUI (default http://127.0.0.1:7860)
```

### Windows (PowerShell)
```powershell
.\setup.ps1       # Auto-detect hardware -> install dependencies -> generate config.local.json5
.\start.ps1       # Launch Bear Whisper WebUI
```

### Useful Setup Options
```bash
./setup.sh --backend cu124        # Force NVIDIA CUDA 12.4 backend
./setup.sh --backend rocm62       # Force AMD ROCm 6.2 backend (Linux / WSL2)
./setup.sh --backend cpu          # Force CPU backend
./setup.sh --reconfigure          # Re-detect hardware and refresh config.local.json5 without reinstalling
```

---

## 2. Platform Notes

### NVIDIA GPU (CUDA 12.4)
- Requires an NVIDIA driver supporting CUDA 12.x (no system-wide CUDA Toolkit or cuDNN installation needed; `uv` manages the runtime libraries automatically);
- **Full-stack GPU acceleration**: supports all model families and pipeline stages out of the box — **Faster-Whisper**, **Distil-Whisper**, **Kotoba-Whisper / Anime-Whisper** (CTranslate2 CUDA), **Qwen3-ASR** (BF16/FP16 GPU), **RoFormer** vocal isolation, **MMS-FA** alignment, and **pyannote-3.1** diarization (plus CPU ONNX models **Parakeet-TDT** and **SenseVoice-Small**);
- Automatically tunes default precision and model based on VRAM:
  - ≥ 10 GB VRAM: `float16` + `large-v3`
  - 5–9 GB VRAM: `int8_float16` + `large-v3`
  - < 5 GB VRAM: `int8` + `large-v3-turbo`

### AMD GPU (ROCm 6.2)
- **Native Linux**: install `ffmpeg` and AMD ROCm 6.2+ drivers, and ensure your user belongs to the `render` and `video` groups;
- **Windows 11 + WSL2**: to unlock AMD GPU acceleration on Windows, install AMD ROCm for WSL inside WSL2 (Ubuntu), run `./setup.sh` and `./start.sh`, then open `http://127.0.0.1:7860` from your Windows browser;
- **Automatic Backend Routing**: because `faster-whisper` (CTranslate2) does not support ROCm GPUs, Bear Whisper automatically routes Whisper models to PyTorch native `whisper` (ROCm FP16) and configures `HSA_OVERRIDE_GFX_VERSION` for RDNA 2 / RDNA 3 GPUs when needed. **Qwen3-ASR**, **RoFormer vocal isolation**, **MMS-FA alignment**, and **pyannote-3.1** all run natively on ROCm GPU.

### Apple Silicon / CPU-Only
- Defaults to `faster-whisper int8` + `ten-vad-skip-gaps` + `sherpa-onnx` CPU speaker diarization;
- For fast CPU transcription, try the ONNX models:
  - Chinese / Cantonese / English / Japanese / Korean: `sensevoice-small` (10–15x realtime)
  - English / 25 European languages: `parakeet-tdt-0.6b-v2` / `parakeet-tdt-0.6b-v3`

---

## 3. Configuration Precedence & Secrets

Personal secrets (`.env`) are never tracked in Git:
1. Edit `.env` (automatically created from `.env.example` during setup) to set optional keys:
   - `HF_TOKEN` (only required for `pyannote-3.1` speaker diarization)
   - `WHISPER_WEBUI_LLM_BASE_URL`, `WHISPER_WEBUI_LLM_API_KEY`, `WHISPER_WEBUI_LLM_MODEL` (for custom LLM post-processing)
   - `QWEN3_ASR_SOURCE` (`huggingface` by default; optional `modelscope` mirror)
2. Configuration precedence (highest to lowest):
   **WebUI / CLI flags > `.env` environment variables > `config.local.json5` (auto-detected) > `config.json5` (defaults)**
