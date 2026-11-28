# 🐻 📊 Bear Whisper — User Guide

**English** | [简体中文](USAGE.zh-CN.md)

This guide walks through every workflow in **Bear Whisper**, from one-click WebUI transcription and custom presets to LLM subtitle translation, CLI batch processing, and the OpenAI-compatible HTTP API.

---

## 1. WebUI Overview

Launch the WebUI with `./start.sh` (Linux / WSL2 / macOS) or `.\start.ps1` (Windows), then open `http://127.0.0.1:7860` in your browser.

### Top Control Bar
- **🌐 Language (`中文` / `English`)**: Switches all interface labels, built-in preset names/descriptions, and statistics cards live.
- **🎨 Color Theme**: Pick from 6 palettes (`Bear Amber`, `Ocean Blue`, `Forest Emerald`, `Violet Nebula`, `Rose Sakura`, `Monochrome Ink`) — applied immediately and remembered in your browser.
- **🌓 Light / Dark Mode**: Toggles light and dark surfaces across all 6 color palettes (12 visual combinations total).

### The 4 Tabs
1. **⚡ Quick Transcribe**: Streamlined daily workflow with scenario presets, file/URL/mic input, vocal isolation, VAD, alignment, diarization, and LLM post-processing.
2. **🎛️ Advanced Settings**: Exposes every decoding parameter (temperature, beam size, hotwords, repetition penalty, no-repeat n-gram, hallucination silence threshold, VAD padding/prompt window, and custom LLM API settings).
3. **✨ Subtitle Post-Process (JSON / SRT)**: Process an existing `.json` or `.srt` subtitle file without re-transcribing audio.
   - **LLM-only mode**: Upload only the `.srt` or `.json` file (leave audio empty) to proofread, translate, generate bilingual subtitles, or clean repetition hallucinations.
   - **Audio + Subtitle mode**: Upload both the source audio/video and subtitle file to run **MMS-FA word alignment** or **Speaker Diarization**.
4. **📊 Stats & Hardware**: Displays detected CPU/RAM/GPU/accelerator, active Whisper backend, cumulative session metrics, and a history table of completed jobs (duration, segment count, character count, elapsed time, and real-time speedup `RTF`).

---

## 2. Choosing the Right Recognition Model

Bear Whisper automatically routes each model to its optimal backend:

| Scenario | Recommended Model | Why |
|---|---|---|
| Clear Chinese / mixed Chinese-English (GPU) | `qwen3-asr-1.7b` or `large-v3` | Top accuracy on Chinese speech and technical terms; supports `hotwords` context |
| General Japanese videos / podcasts / talks | `kotoba-whisper-v2.0` | Japanese-specialized distilled Whisper (~6× faster than `large-v3`, SOTA Japanese accuracy) |
| Japanese anime / VTuber / drama CDs | `anime-whisper` | Fine-tuned on ~5,300h of anime & voice-acting audio; preserves natural spoken phrasing |
| Japanese ↔ English bilingual audio | `kotoba-whisper-bilingual-v1.0` | Specialized for mixed Japanese-English speech and JP↔EN translation |
| Pure English videos / podcasts / talks | `parakeet-tdt-0.6b-v2` | Non-autoregressive TDT architecture: native word timestamps, punctuation, virtually zero repetition loops |
| 25 European languages (EN/DE/FR/ES/IT/RU/NL/PL…) | `parakeet-tdt-0.6b-v3` | Fast, accurate multilingual European recognition without Whisper looping |
| Fast English on GPU | `distil-large-v3.5` / `distil-large-v3` | 4–6× faster than `large-v3` with near-identical English accuracy |
| Fast general multilingual (GPU or CPU) | `large-v3-turbo` | 2–3× faster than `large-v3` across 99 languages |
| Ultra-fast CPU recognition (ZH / YUE / EN / JA / KO) | `sensevoice-small` | ONNX model running 10–15× realtime on CPU with built-in punctuation & ITN |
| Heavy BGM / anime / movies | `large-v3` + RoFormer | Pair with `mel-band-roformer` or `bs-roformer` to eliminate music-induced hallucinations |
| Direct speech-to-English translation | `large-v3` (`task=translate`) | Native Whisper speech translation (for translating into any other language, use LLM Post-Processing) |

---

## 3. Scenario Presets & Custom Presets

### Built-in Presets
Select a preset from the **🎯 Scenario Preset** dropdown at the top of **Quick Transcribe** or **Advanced Settings** to auto-fill recommended parameters (you can still tweak any field afterward).

### Managing Custom Presets
Expand **💾 Custom Presets** below the preset selector:
- **Save Current Settings**: Enter a name (or leave blank to overwrite the currently selected custom preset) and click **Save**. Stored persistently in `user_presets.json`.
- **Duplicate Preset**: Select any built-in or custom preset and click **Duplicate** to create an editable copy (`<name> - 副本` if no custom name is entered).
- **Delete Preset**: Deletes the currently selected `[Custom]` preset (built-in presets are protected).
- **Security**: API keys and tokens (`llm_api_key`, `api_key`, `auth_token`) are strictly stripped and never written to `user_presets.json`.

---

## 4. Audio Preprocessing, Alignment & Speaker Diarization

### Vocal Isolation / Denoising (RoFormer)
Runs in an isolated subprocess and releases 100% of VRAM before ASR loads:
- `none`: Clean speech / studio audio (fastest).
- `mel-band-roformer`: Balanced vocal extraction for commentary, vlogs, and anime with BGM.
- `bs-roformer`: Strongest separation for loud movie soundtracks or gameplay recordings.
- `mel-band-roformer-denoise`: Removes hum, fan noise, and ambient chatter without music separation artifacts.

### Voice Activity Detection (VAD)
- **`ten-vad-skip-gaps`** *(recommended)*: Fast ONNX neural VAD that skips intros, outros, and silent gaps, preventing silence hallucinations.
- **`ten-vad`**: Keeps and transcribes non-speech gaps as separate segments.
- Continuous speech longer than `VAD Max Segment Length` (default `30s`) is automatically split at the lowest short-time RMS energy valley (natural breath pause) instead of cutting mid-word.

### Word-Level Forced Alignment (`mms-fa`)
Enable `alignment = mms-fa` when you need frame-accurate subtitle timing or precise mid-sentence speaker turn boundaries (especially useful with `qwen3-asr` or `large-v3`).

### Speaker Diarization
- **`auto`** *(default)*: Automatically selects **`pyannote-3.1`** when a HuggingFace token (`HF_TOKEN` / `auth_token` / `huggingface-cli login`) is detected, and falls back to **`sherpa-onnx`** otherwise.
- **`sherpa-onnx`** (CPU): Runs locally via ONNX with Pyannote 3.0 segmentation + 3D-Speaker ERes2Net embeddings.
- **`pyannote-3.1`** (GPU): High accuracy on long recordings; requires `HF_TOKEN` in `.env` after accepting HuggingFace terms for `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.
- **Clean Subtitle Export**: By default, `Write speaker labels into SRT/VTT` is **unchecked** — subtitles split cleanly on speaker turns without cluttering lines with `(SPEAKER_00)`, while `-result.json` always retains full speaker metadata.

---

## 5. LLM Subtitle Post-Processing

Bear Whisper integrates with **any OpenAI-compatible `/chat/completions` API** (OpenAI, DeepSeek, Gemini-compatible gateways, local Ollama, vLLM, etc.).

### Configuration (`.env`)
```env
WHISPER_WEBUI_LLM_BASE_URL=https://api.deepseek.com/v1
WHISPER_WEBUI_LLM_API_KEY=sk-your-key
WHISPER_WEBUI_LLM_MODEL=deepseek-chat
# Optional: per-batch timeout in seconds (default 300; 0 = unlimited)
WHISPER_WEBUI_LLM_TIMEOUT=300
# Optional: 0 = full subtitle in one shot (default); >0 = batched with rolling history
WHISPER_WEBUI_LLM_BATCH_SIZE=0
```
For local **Ollama** (no key required):
```env
WHISPER_WEBUI_LLM_BASE_URL=http://127.0.0.1:11434/v1
WHISPER_WEBUI_LLM_MODEL=qwen2.5:14b
```

### Modes
- **`proofread`**: Fixes homophones, ASR typos, terminology, and punctuation in the original language.
- **`translate`**: Cleans ASR errors and translates subtitles into your chosen `Target Language` (custom languages supported).
- **`bilingual`**: Outputs two-line subtitles (`Translation\nOriginal`) per segment while preserving exact timestamps.

### Automatic ASR Cleanup & Context Modes
- Timestamps (`start`, `end`) are sent with each segment so the LLM automatically removes **consecutive ASR repetition loops**, **phantom outro/watermark hallucinations**, and **excessive meaningless filler spam** while preserving genuine dialogue.
- **Full-Subtitle Mode (`Batch Size = 0`, default)**: Sends the entire subtitle in a single request for maximum cross-video consistency. If output hits a model's max-token limit, Bear Whisper salvages parsed segments and automatically continues the tail with processed history.
- **Batched Mode (`Batch Size > 0`, e.g. `50`)**: Sends batches of `N` segments while automatically attaching all previously processed segments as rolling read-only history (`previously_processed_readonly`).
- Uses SSE streaming, `<think>` tag stripping, automatic split-retry on malformed JSON, and a 3-strike circuit breaker so timeouts never freeze the UI.

---

## 6. Command-Line Usage (`cli.sh` / `cli.ps1`)

```bash
# 1. General Chinese video with Qwen3-ASR + MMS-FA alignment
./cli.sh --model qwen3-asr-1.7b --language Chinese --vad ten-vad-skip-gaps --alignment mms-fa -o ./out video.mp4

# 2. English podcast with Parakeet-TDT v2
./cli.sh --model parakeet-tdt-0.6b-v2 --language English --vad ten-vad-skip-gaps --vad_max_merge_size 18 podcast.mp3

# 3. Heavy BGM video with BS-RoFormer vocal isolation + Whisper large-v3
./cli.sh --model large-v3 --vocal_isolation bs-roformer --vad ten-vad-skip-gaps --repetition_penalty 1.1 movie.mkv

# 4. Transcribe + LLM bilingual translation (reads API settings from .env)
./cli.sh --model parakeet-tdt-0.6b-v2 --llm_postprocess True --llm_task bilingual --llm_target_language "简体中文" talk.mp4

# 5. Transcribe directly from a URL (YouTube, Bilibili, etc. via yt-dlp)
./cli.sh --model large-v3-turbo "https://www.youtube.com/watch?v=..."
```
*(On Windows PowerShell, replace `./cli.sh` with `.\cli.ps1`.)*

---

## 7. OpenAI-Compatible HTTP API

Enable the `/v1/audio/transcriptions` endpoint by setting `WHISPER_WEBUI_API_KEY` in `.env` (or starting with `./start.sh --openai_api True`):

### `curl` Example
```bash
curl -H "Authorization: Bearer $WHISPER_WEBUI_API_KEY" \
  -F file=@sample.mp3 \
  -F model=large-v3-turbo \
  -F response_format=srt \
  -F vad=ten-vad-skip-gaps \
  -F llm_postprocess=true \
  -F llm_task=translate \
  -F llm_target_language="简体中文" \
  http://127.0.0.1:7860/v1/audio/transcriptions
```

### Python OpenAI SDK Example
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="your-key")
with open("sample.mp3", "rb") as f:
    res = client.audio.transcriptions.create(
        model="parakeet-tdt-0.6b-v2",
        file=f,
        response_format="verbose_json",
        extra_body={"vad": "ten-vad-skip-gaps", "alignment": "none"},
    )
print(res.text)
```

---

## 8. Output Files & Troubleshooting

### Output Files
Every run produces 4 files (plus an `All_Output-*.zip` archive when uploading multiple files):
- `*-subs.srt` — SubRip subtitles (compatible with most video players & editors)
- `*-subs.vtt` — WebVTT subtitles (for browsers and preview)
- `*-transcript.txt` — Plain text transcript
- `*-result.json` — Complete structured data (segments, word timestamps, speaker metadata — re-uploadable into Tab 3!)

### Troubleshooting Tips
- **Whisper repeats the same sentence during silence**: Ensure VAD is set to `ten-vad-skip-gaps`; for English/European audio, switch to `parakeet-tdt-0.6b-v2` / `v3`, or set `repetition_penalty = 1.1` / uncheck `Condition on previous text` in Advanced Settings, or enable LLM Post-Processing to clean residual loops.
- **Slow HuggingFace downloads**: Set `HF_ENDPOINT=https://hf-mirror.com` and/or `QWEN3_ASR_SOURCE=modelscope` in `.env`.
- **LLM translation times out on slow reasoning models**: Increase `Batch Timeout` (or set `0` for unlimited) and/or set `Batch Size` to `20–40`.
- **Changed GPU or updated `.env` tokens**: Run `./setup.sh --reconfigure` (or `.\setup.ps1 -Reconfigure`) to refresh `config.local.json5` automatically.
