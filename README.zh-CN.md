# 🐻 📊 Bear Whisper

[English](README.md) | **简体中文**

**Bear Whisper** 是一款基于 [aadnk/whisper-webui](https://gitlab.com/aadnk/whisper-webui)（Apache License 2.0）深度增强的多引擎语音识别与字幕工作台，提供 **中/英双语界面**、**6 套配色 × 明暗主题切换**、**📊 运行统计与硬件监控**，以及 **NVIDIA CUDA / AMD ROCm / Apple Silicon / CPU 跨平台自动检测与一键部署**。

> **开源协议与归属声明（Apache-2.0）**：本项目衍生自 [aadnk/whisper-webui](https://gitlab.com/aadnk/whisper-webui)，继续遵循 [Apache License 2.0 开源协议](LICENSE.md)。  
> **模型权重提示**：本仓库不含任何模型权重文件，所有模型均在本地运行时按需下载；启用 `mms-fa` 词级强制对齐时下载的 Meta MMS 权重遵循 CC-BY-NC 4.0（仅限非商业用途）；启用 `pyannote-3.1` 需用户自行在 HuggingFace 同意模型协议并配置个人 Token。

---

## 🌟 为什么选择 Bear Whisper？（对比传统方案的优势）

相比常见的单一 Whisper 封装界面或基础转写脚本，**Bear Whisper** 围绕“成片级字幕质量、显存与硬件效率、开箱即用”做了系统化设计：

- **打破单一引擎局限，按场景一键切换最优架构**：多数同类工具仅绑定 Whisper 家族；Bear Whisper 在同一条流水线中原生整合 **5 大识别引擎**（Faster-Whisper / OpenAI Whisper、Distil-Whisper、Qwen3-ASR、NVIDIA Parakeet-TDT v2/v3、SenseVoice-Small）——英文/欧洲语种可用非自回归 Parakeet 从根源告别复读幻觉，中文可用 Qwen3-ASR 提升准确率，纯 CPU 机器可用 SenseVoice 跑出 10–15x 实时速度，无需反复更换工具。
- **全流程子进程显存隔离，小显存同样跑满全链路**：RoFormer 人声分离/降噪与 Meta MMS-FA 词级强制对齐均在独立子进程运行，结束后 100% 归还显存再加载识别模型，避免传统单进程串联导致的显存溢出（6 GB 显存笔记本也能顺畅跑完人声分离 + 识别 + 对齐 + 分人全套流程）。
- **单次解码缓存 + 更精准的分段切分**：用单次解码 PCM `memmap` 缓存替代传统反复 `ffmpeg -ss` 定位，消除 VBR 音视频的时间轴漂移；默认采用轻快的 **TEN-VAD (ONNX)**，并针对超过 30 秒的连续语音在能量谷底自动寻找自然停顿切分。
- **双后端说话人分离 + 干净字幕导出**：同时提供 GPU 加速的 `pyannote-3.1` 与 CPU `sherpa-onnx` 双后端（默认 `auto` 自动识别：检测到已配置 HuggingFace Token 时用 `pyannote-3.1`，否则自动用 `sherpa-onnx`），支持词级换人自动分句，并默认在 SRT/VTT 字幕中隐藏 `(SPEAKER_XX)` 前缀（同时在 JSON 保留完整说话人信息），无需手动二次清洗。
- **带时间轴的全局上下文 LLM 字幕精校（不止逐行机翻）**：将精确时间轴连同**整份字幕（或带完整前文滚动历史的批次）**发送给任意 OpenAI 兼容接口，不仅保持全片术语与语气一致，还能直接识别并剔除 ASR 复读幻觉、片尾水印和无意义杂音刷屏；内置 SSE 流式接收、截断抢救与超时熔断，稳定不卡死。
- **真正跨硬件自适应与全接口覆盖**：自动探测 NVIDIA CUDA、AMD ROCm、Apple Silicon 与 CPU 并生成本机最优配置——在 AMD ROCm 显卡上自动切换 PyTorch 原生 GPU 加速，避免因底层库仅支持 CUDA 而报错或退回 CPU；一套部署同时提供双语多主题 WebUI、CLI 命令行与 OpenAI 兼容 `/v1/audio/transcriptions` 接口。

---

## ✨ 主要特性

- **🐻📊 现代化双语 WebUI（Gradio 5）**：
  - 支持 **English / 中文** 一键实时切换（含全部预设名称、说明、标签与统计面板）；
  - 提供 **6 套配色主题**（暖熊琥珀 / 深海蔚蓝 / 森林翠绿 / 紫罗兰星云 / 樱花粉霞 / 极简墨黑）× **明/暗模式** 自由组合并记忆偏好；
  - 内置 **📊 运行统计与硬件概览** 面板，实时展示硬件加速状态、音频时长、字幕条数、字数、耗时与实时倍率（RTF）；
  - 内置 **12 套中英双语场景预设**，并支持自定义预设保存、复制与删除（自动剥离密钥）。
- **🎙️ 丰富的多引擎识别模型（22 个模型）**：
  - **Faster-Whisper / OpenAI Whisper**：`tiny` / `base` / `small` / `medium` / `large-v1..v3` / `large-v3-turbo` / `small.en` / `medium.en`
  - **Distil-Whisper（英文提速 4–6 倍）**：`distil-medium.en` / `distil-large-v3` / `distil-large-v3.5`
  - **日语专精 Whisper**：`kotoba-whisper-v2.0`（通用日语极速高准）、`kotoba-whisper-bilingual-v1.0`（日英双语/互译）、`anime-whisper`（二次元动漫/声优/VTuber 专精）
  - **Alibaba Qwen3-ASR**：`qwen3-asr-0.6b` / `qwen3-asr-1.7b`（默认从全球 HuggingFace 官方源下载，国内用户可在 `.env` 中设置 `QWEN3_ASR_SOURCE=modelscope` 切换魔搭高速源）
  - **NVIDIA Parakeet-TDT（非自回归、自带词级时间轴、几乎零复读幻觉）**：`parakeet-tdt-0.6b-v2`（英文）、`parakeet-tdt-0.6b-v3`（欧洲 25 语种）
  - **Alibaba SenseVoice-Small（ONNX CPU 极速 10–15x 实时）**：`sensevoice-small`（中 / 粤 / 英 / 日 / 韩）
- **✂️ 音频预处理与时间轴增强**：
  - **RoFormer 人声分离 / 降噪**（`mel-band-roformer`、`bs-roformer`、`mel-band-roformer-denoise`，独立子进程执行并彻底释放显存）；
  - **TEN-VAD**（`sherpa-onnx` 默认高速分段）+ 超长语音能量谷底自动切分 + 单次解码 PCM memmap 缓存；
  - **Meta MMS-FA 多语种词级强制对齐** + **双后端说话人分离**（`pyannote-3.1` GPU / `sherpa-onnx` CPU，支持词级换人分句与默认无标签干净字幕导出）。
- **🤖 全局上下文 LLM 字幕后处理**：
  - 兼容任意 OpenAI 协议接口（OpenAI / DeepSeek / Gemini / Ollama / vLLM 等）；
  - 支持 **校对（proofread）**、**翻译（translate）**、**双语字幕（bilingual）**，并支持上传已有 JSON/SRT 单独后处理；
  - 结合时间轴自动清理 ASR 复读幻觉、片尾水印与无意义杂音刷屏；
  - 支持 **整份字幕一口气发送**（`batch_size=0`）或 **分批滚动历史上下文**，具备 SSE 流式接收、截断抢救与超时熔断保护。
- **🚀 跨平台硬件自动检测与一键部署**：
  - 自动识别 **NVIDIA CUDA**、**AMD ROCm**、**Apple Silicon** 与 **CPU** 并生成 `config.local.json5`；详见 [跨平台部署指南](DEPLOY.zh-CN.md)（[English](DEPLOY.md)）。

---

## 🚀 快速开始

### Linux / WSL2 / macOS
```bash
./setup.sh        # 自动检测硬件、安装匹配依赖并生成本机最优配置
./start.sh        # 启动 Bear Whisper WebUI (http://127.0.0.1:7860)
```

### Windows（PowerShell）
```powershell
.\setup.ps1
.\start.ps1
```

### 命令行转写（CLI）
```bash
./cli.sh --model large-v3-turbo --vad ten-vad-skip-gaps video.mp4
```

### 可选配置（`.env`）
复制 `.env.example` 为 `.env`（运行 `setup.sh` / `setup.ps1` 会自动生成，已加入 `.gitignore`）：
- `HF_TOKEN`：仅启用 `pyannote-3.1` 说话人分离时需要；
- `WHISPER_WEBUI_LLM_BASE_URL` / `WHISPER_WEBUI_LLM_API_KEY` / `WHISPER_WEBUI_LLM_MODEL`：自定义 LLM 校对/翻译接口；
- `QWEN3_ASR_SOURCE`：默认 `huggingface`（全球官方源），国内网络可设为 `modelscope` 加速下载。

## 📚 使用与部署文档
- **[详细使用指南](USAGE.zh-CN.md)**（[English](USAGE.md)）— WebUI 操作、模型与预设选择、LLM 校对翻译、CLI 命令行与 OpenAI 接口
- **[跨平台部署指南](DEPLOY.zh-CN.md)**（[English](DEPLOY.md)）— NVIDIA CUDA、AMD ROCm、Apple Silicon 与 CPU 部署说明

---

## 🙏 致谢

Bear Whisper 的实现离不开以下优秀的开源项目与研究团队：

- **[aadnk/whisper-webui](https://gitlab.com/aadnk/whisper-webui)** — 本项目衍生自其开源代码库（Apache-2.0），奠定了核心架构基础。
- **[OpenAI Whisper](https://github.com/openai/whisper)**、**[SYSTRAN faster-whisper](https://github.com/SYSTRAN/faster-whisper)** 与 **[CTranslate2](https://github.com/OpenNMT/CTranslate2)** — 多语种语音识别与高性能推理核心。
- **[Distil-Whisper](https://github.com/huggingface/distil-whisper)**、**[Kotoba-Whisper](https://huggingface.co/kotoba-tech)** 与 **[Anime-Whisper](https://huggingface.co/litagin/anime-whisper)** — 优秀的英文蒸馏与日语专精 Whisper 模型。
- **[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)** 与 **[FunAudioLLM SenseVoice](https://github.com/FunAudioLLM/SenseVoice)** — 高精度中英多语种及极速 ONNX 语音识别模型。
- **[NVIDIA NeMo Parakeet-TDT](https://huggingface.co/nvidia)** — 高准确度、低幻觉的英文与欧洲 25 语种非自回归识别模型。
- **[k2-fsa / sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** 与 **[TEN-VAD](https://github.com/TEN-framework/ten-vad)** — 轻量高效的跨平台 ONNX VAD、ASR 与说话人分离引擎。
- **[audio-separator](https://github.com/nomadkaraoke/python-audio-separator)** 与 **RoFormer** — Mel-Band / BS-RoFormer 人声分离与降噪能力。
- **[Meta MMS-FA (torchaudio)](https://pytorch.org/audio/)** 与 **[uroman](https://github.com/isi-nlp/uroman)** — 多语种词级强制对齐。
- **[pyannote.audio](https://github.com/pyannote/pyannote-audio)** — 神经网络说话人分离框架。
- **[Gradio](https://github.com/gradio-app/gradio)**、**[yt-dlp](https://github.com/yt-dlp/yt-dlp)**、**[FFmpeg](https://ffmpeg.org/)** 与 **[uv](https://github.com/astral-sh/uv)** — 现代 WebUI、音视频拉取处理与极速环境管理。
