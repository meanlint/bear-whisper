# 🐻 📊 Bear Whisper — 跨平台部署指南

[English](DEPLOY.md) | **简体中文**

Bear Whisper 内置**硬件自动检测与最优配置生成**，支持在各类设备上通过一条命令完成部署：
- **NVIDIA GPU（Linux / Windows / WSL2 + CUDA 12.4）**：按显存大小自动匹配 `float16` / `int8_float16` / `int8` 与 `faster-whisper`；
- **AMD GPU（Linux / WSL2 + ROCm 6.2）**：自动切换 PyTorch 原生 `whisper` (ROCm FP16) + `Qwen3-ASR` (BF16) 并按显卡架构自动配置 ROCm 兼容环境变量；
- **Apple Silicon / 通用 CPU**：自动启用 `faster-whisper int8`、`Parakeet-TDT` 与 `SenseVoice-Small` (ONNX) 高速方案。

---

## 一、一键部署

### Linux / WSL2 / macOS
```bash
chmod +x setup.sh start.sh cli.sh
./setup.sh        # 自动检测硬件 -> 安装匹配后端依赖 -> 生成 config.local.json5
./start.sh        # 启动 Bear Whisper WebUI (默认 http://127.0.0.1:7860)
```

### Windows（PowerShell）
```powershell
.\setup.ps1       # 自动检测硬件 -> 安装依赖 -> 生成 config.local.json5
.\start.ps1       # 启动 Bear Whisper WebUI
```

### 常用参数
```bash
./setup.sh --backend cu124        # 强制安装 NVIDIA CUDA 12.4 后端
./setup.sh --backend rocm62       # 强制安装 AMD ROCm 6.2 后端 (Linux / WSL2)
./setup.sh --backend cpu          # 强制安装 CPU 后端
./setup.sh --reconfigure          # 仅重新检测硬件并刷新 config.local.json5，不重装依赖
```

---

## 二、各计算平台说明

### 1. NVIDIA GPU（CUDA 12.4）
- 需安装支持 CUDA 12.x 的官方显卡驱动（无需手动安装系统级 CUDA Toolkit 或 cuDNN，由 `uv` 自动管理）；
- **全套模型与流水线满血加速**：原生支持全部识别引擎与后处理模块，包括 **Faster-Whisper**、**Distil-Whisper**、**Kotoba-Whisper / Anime-Whisper**（CTranslate2 CUDA）、**Qwen3-ASR**（BF16/FP16 GPU）、**RoFormer 人声分离**、**MMS-FA 词级对齐** 与 **pyannote-3.1 说话人分离**（同时兼容 **Parakeet-TDT** 与 **SenseVoice-Small** 等 ONNX 模型）；
- 根据显存大小自动设定默认精度与默认模型（可在 WebUI 中随时自由切换任意模型）：
  - 显存 ≥ 10 GB：`float16` + `large-v3`
  - 显存 5–9 GB：`int8_float16` + `large-v3`
  - 显存 < 5 GB：`int8` + `large-v3-turbo`

### 2. AMD GPU（ROCm 6.2）
- **Linux 原生**：安装 `ffmpeg` 与系统 ROCm 6.2+ 驱动，并将当前用户加入 `render` 与 `video` 用户组后重新登录；
- **Windows 11 + WSL2**：如需在 Windows 上使用 AMD 独显 GPU 加速，建议在 WSL2（Ubuntu）中安装 AMD ROCm for WSL 运行时后执行 `./setup.sh`，随后在 Windows 浏览器访问 `http://127.0.0.1:7860`；
- **自动适配机制**：因 `faster-whisper`（CTranslate2）不支持 ROCm，程序会自动切换 Whisper 后端为 PyTorch 原生 `whisper`（GPU FP16），并针对需要兼容参数的 RDNA 2 / RDNA 3 架构自动配置 `HSA_OVERRIDE_GFX_VERSION`。同时 **Qwen3-ASR**、**RoFormer 人声分离**、**MMS-FA 对齐**与 **pyannote-3.1** 均原生运行在 ROCm GPU 上。

### 3. Apple Silicon / 通用 CPU
- 默认采用 `faster-whisper int8` + `ten-vad-skip-gaps` + `sherpa-onnx` CPU 说话人分离；
- 无独显场景强烈推荐配合以下 ONNX 极速模型：
  - 中文 / 粤语 / 英 / 日 / 韩：`sensevoice-small`（10–15x 实时速度）
  - 英文 / 欧洲 25 语种：`parakeet-tdt-0.6b-v2` / `parakeet-tdt-0.6b-v3`

---

## 三、配置文件优先级与密钥管理

个人密钥（`.env`）不会被纳入 Git 版本控制：
1. 编辑项目目录中的 `.env`（由 `setup.sh` / `setup.ps1` 自动从 `.env.example` 创建），按需填入：
   - `HF_TOKEN`（仅启用 `pyannote-3.1` 说话人分离时需要）
   - `WHISPER_WEBUI_LLM_BASE_URL`、`WHISPER_WEBUI_LLM_API_KEY`、`WHISPER_WEBUI_LLM_MODEL`（如需自定义 LLM 字幕校对/翻译）
   - `QWEN3_ASR_SOURCE`（默认 `huggingface` 全球源；国内网络可设为 `modelscope`）
2. 配置优先级从高到低为：
   **WebUI 界面 / 命令行参数 > `.env` 环境变量 > `config.local.json5`（硬件自动检测生成） > `config.json5`（通用默认）**
