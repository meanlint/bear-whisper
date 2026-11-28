# 🐻 📊 Bear Whisper — 详细使用指南

[English](USAGE.md) | **简体中文**

本指南详细介绍 **Bear Whisper** 的完整使用方法，涵盖 WebUI 四大功能页、模型选择与预设管理、人声分离与对齐分人、LLM 字幕精校/翻译、命令行批量转写及 OpenAI 兼容接口。

---

## 一、WebUI 界面导览

运行 `./start.sh`（Linux / WSL2 / macOS）或 `.\start.ps1`（Windows）后，在浏览器访问 `http://127.0.0.1:7860`。

### 顶部控制栏
- **🌐 界面语言（`中文` / `English`）**：实时切换全部界面文案、内置预设名称与说明、统计面板语言。
- **🎨 配色主题**：内置 6 套配色（暖熊琥珀 / 深海蔚蓝 / 森林翠绿 / 紫罗兰星云 / 樱花粉霞 / 极简墨黑），点击即刻生效并自动记忆。
- **🌓 切换明/暗模式**：浅色与深色模式一键切换，与 6 套配色自由组合成 12 种风格。

### 四个功能标签页
1. **⚡ 快速转写（推荐）**：日常最常用页面，支持场景预设、单/多文件批量上传、视频链接（`yt-dlp`）与麦克风录音，集成人声分离、VAD、词级对齐、说话人分离与 LLM 后处理。
2. **🎛️ 完整高级参数**：开放全部底层解码参数（Temperature、Beam Size、热词 Hotwords、复读惩罚、禁止重复 N-gram、静音幻觉阈值、VAD 留白/滑窗、自定义 LLM API 地址/超时/批次大小）。
3. **✨ 字幕后处理（已有 JSON / SRT）**：无需重新识别音视频，直接处理已有字幕文件：
   - **纯字幕 LLM 模式**：只上传 `.srt` 或 `.json`（不传音视频），即可直接执行校对、翻译、双语字幕生成与复读幻觉清理；
   - **音视频 + 字幕模式**：同时上传原音视频与字幕，可补跑 **MMS-FA 词级对齐** 或 **说话人分离**。
4. **📊 运行统计与硬件概览**：查看本机 CPU/内存/显卡/推荐加速方案、当前生效配置，以及本次会话的累计统计和历史任务明细表（音频时长、字幕条数、字数、耗时、实时倍率 RTF）。

---

## 二、如何选择最合适的识别模型

Bear Whisper 会根据所选模型自动路由到对应引擎，无需手动切换底层后端：

| 使用场景 | 推荐模型 | 原因 |
|---|---|---|
| 清晰中文 / 中英混合视频（有独显） | `qwen3-asr-1.7b` 或 `large-v3` | 中文准确率高，原生支持热词/专有名词提示 |
| 通用日语视频 / 播客 / 访谈 | `kotoba-whisper-v2.0` | 日语专精蒸馏 Whisper，比 `large-v3` 快约 6 倍且日语字错率极低 |
| 日语动漫 / VTuber / 广播剧 / 声优 | `anime-whisper` | 基于 5,300 小时动漫声优语料微调，擅长自然口语、语气词与二次元台词 |
| 日英双语混说 / 日英互译 | `kotoba-whisper-bilingual-v1.0` | 专攻日英双语识别与互译 |
| 纯英文视频 / 播客 / 演讲 | `parakeet-tdt-0.6b-v2` | 非自回归架构，自带精准词时间轴与标点，几乎无复读幻觉 |
| 欧洲 25 种语言（英/德/法/西/意/俄/荷等） | `parakeet-tdt-0.6b-v3` | 欧洲多语种高速高准，不易复读 |
| 英文 GPU 极速识别 | `distil-large-v3.5` / `distil-large-v3` | 比 `large-v3` 快 4–6 倍，英文精度接近 |
| 多语种通用极速 | `large-v3-turbo` | 覆盖 99 语种，速度比 `large-v3` 快 2–3 倍 |
| 无独显 / CPU 极速（中/粤/英/日/韩） | `sensevoice-small` | ONNX 引擎，纯 CPU 可达 10–15x 实时速度，自带标点与 ITN |
| 带强 BGM / 动漫 / 影视剧 / 游戏录屏 | `large-v3` + RoFormer | 先用 `mel-band-roformer` / `bs-roformer` 提取纯净人声 |
| 外语直接转英文字幕 | `large-v3`（任务选 `translate`） | Whisper 原生语音译英（若要译成中文或其他语言请用 LLM 后处理） |

---

## 三、场景预设与自定义预设

### 内置预设
在 **快速转写** 或 **完整高级参数** 顶部下拉选择 **🎯 场景预设**，即可自动填充该场景的最佳参数组合，之后仍可自由微调。

### 自定义预设管理
展开预设下方的 **💾 管理自定义预设**：
- **保存当前参数**：输入名称（若留空且当前选中了某个自定义预设，则覆盖更新它）点击保存，持久化至 `user_presets.json`；
- **从内置/已有预设复制**：选中任意预设后点击「复制」，即可生成可自由修改的副本；
- **删除**：删除当前选中的 `[自定义]` 预设（内置预设不可删改）；
- **安全保障**：保存预设时会自动剔除 `llm_api_key`、`api_key`、`auth_token` 等所有密钥字段。

---

## 四、人声分离、词级对齐与说话人分离

### 人声分离 / 降噪（RoFormer）
运行在独立子进程中，完成后 100% 释放显存再加载识别模型：
- `none`：干净人声/播客/网课（默认，最快）；
- `mel-band-roformer`：通用 BGM 解说、Vlog、动漫，兼顾速度与分离度；
- `bs-roformer`：配乐/爆炸音效极响的电影与游戏录屏，分离效果最强；
- `mel-band-roformer-denoise`：专攻风扇声、电流声、环境底噪（无音乐场景）。

### 语音活动检测（VAD）
- **`ten-vad-skip-gaps`**（推荐）：高速 ONNX 神经网络 VAD，自动跳过静音与片头片尾，大幅降低幻觉；
- 超过「最大分段时长」（默认 30 秒）的连续讲话会自动在短时能量最低的换气谷底切分，避免硬切截断单词。

### 词级强制对齐（`mms-fa`）
需要精准压制字幕时间轴或多人对话精细换人切分时，开启 `alignment = mms-fa`（独立子进程运行，多语种通用）。

### 说话人分离
- **`auto`**（默认）：自动检测是否已配置 HuggingFace Token（`.env` 中的 `HF_TOKEN`、`config.json5` 中的 `auth_token` 或 `huggingface-cli` 登录态）——有 Token 时自动使用 **`pyannote-3.1`**，未配置时自动使用 **`sherpa-onnx`**；
- **`sherpa-onnx`**（CPU）：本地 ONNX 分人方案（Pyannote 3.0 分割 + 3D-Speaker ERes2Net 声纹）；
- **`pyannote-3.1`**（GPU）：长视频精度高，需先在 HuggingFace 同意 `pyannote/speaker-diarization-3.1` 与 `pyannote/segmentation-3.0` 协议并在 `.env` 中填入 `HF_TOKEN`；
- **干净字幕导出**：默认**取消勾选**「在字幕（SRT/VTT）中写入说话人标签」，即按换人自动拆行、但字幕里不出现 `(SPEAKER_00)` 前缀；同时 `-result.json` 始终保留完整说话人信息。

---

## 五、LLM 字幕后处理（校对 / 翻译 / 双语 / 清理幻觉）

支持任意 OpenAI 协议兼容接口（OpenAI、DeepSeek、Gemini 兼容网关、本地 Ollama、vLLM 等）。

### 在 `.env` 中配置（推荐，无需每次在界面重填）
```env
WHISPER_WEBUI_LLM_BASE_URL=https://api.deepseek.com/v1
WHISPER_WEBUI_LLM_API_KEY=sk-your-key
WHISPER_WEBUI_LLM_MODEL=deepseek-chat
# 可选：单批超时秒数（默认 300；填 0 表示不限制总超时）
WHISPER_WEBUI_LLM_TIMEOUT=300
# 可选：单批字幕条数（默认 0=整份一次发送；>0=分批并附带前文已处理历史）
WHISPER_WEBUI_LLM_BATCH_SIZE=0
```
本地 **Ollama** 示例（无需 API Key）：
```env
WHISPER_WEBUI_LLM_BASE_URL=http://127.0.0.1:11434/v1
WHISPER_WEBUI_LLM_MODEL=qwen2.5:14b
```

### 三种处理模式
- **`proofread`**：原语种校对，修正同音错字、术语拼写与标点；
- **`translate`**：先基于上下文纠错再翻译为指定目标语言（支持自定义输入任意语种）；
- **`bilingual`**：输出双语字幕（上行译文 + 下行原文），严格保留时间轴。

### 全局上下文与自动清理能力
- 发送给 LLM 的每条字幕均附带起止时间轴，模型会自动剔除 **ASR 连续复读幻觉**、**凭空出现的片尾/水印字幕** 以及 **长段静音区的无意义语气词刷屏**，同时保留正常对白；
- **整份一次性模式（`单批字幕条数 = 0`，默认）**：整份字幕一次发送，全片人称、术语与去重一致性最佳；若超长视频触发输出上限被截断，会自动抢救已解析内容并携带前文续传补完；
- **分批滚动历史模式（`单批字幕条数 > 0`，如 `50`）**：每批处理都会自动附带前面所有已处理好的字幕作为只读上下文；
- 全程采用 SSE 流式传输，自动过滤 `<think>` 思考标签、支持异常拆半重试及连续 3 批失败自动熔断，避免界面卡死。

---

## 六、命令行批量使用（`cli.sh` / `cli.ps1`）

```bash
# 1. 中文高精度视频（Qwen3-ASR + MMS-FA 对齐）
./cli.sh --model qwen3-asr-1.7b --language Chinese --vad ten-vad-skip-gaps --alignment mms-fa -o ./out video.mp4

# 2. 英文播客（Parakeet-TDT v2）
./cli.sh --model parakeet-tdt-0.6b-v2 --language English --vad ten-vad-skip-gaps --vad_max_merge_size 18 podcast.mp3

# 3. 强配乐视频（BS-RoFormer 人声分离 + Whisper large-v3）
./cli.sh --model large-v3 --vocal_isolation bs-roformer --vad ten-vad-skip-gaps --repetition_penalty 1.1 movie.mkv

# 4. 识别并直接输出中英双语字幕（读取 .env 中的 LLM 配置）
./cli.sh --model parakeet-tdt-0.6b-v2 --llm_postprocess True --llm_task bilingual --llm_target_language "简体中文" talk.mp4

# 5. 直接输入视频链接（YouTube / B站等，通过 yt-dlp 下载）
./cli.sh --model large-v3-turbo "https://www.youtube.com/watch?v=..."
```
（Windows PowerShell 下把 `./cli.sh` 换为 `.\cli.ps1` 即可。）

---

## 七、OpenAI 兼容 HTTP 接口

在 `.env` 中设置 `WHISPER_WEBUI_API_KEY`（或启动时传入 `./start.sh --openai_api True`）即可开启 `/v1/audio/transcriptions` 接口：

### `curl` 调用示例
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

### Python OpenAI SDK 示例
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

## 八、输出文件说明与常见问题

### 输出文件
每次任务默认生成 4 个文件（批量多文件还会自动打包 `All_Output-*.zip`）：
- `*-subs.srt`：通用 SRT 字幕文件（适配绝大多数播放器与剪辑软件）
- `*-subs.vtt`：WebVTT 网页字幕文件
- `*-transcript.txt`：纯文本稿件
- `*-result.json`：完整结构化数据（含时间轴、词级时间戳、说话人信息，可直接传回第 3 页二次后处理）

### 常见问题排查
- **静音段反复复读同一句话**：确认 VAD 选为 `ten-vad-skip-gaps`；英文/欧洲语种推荐换用 `parakeet-tdt-0.6b-v2`/`v3`，或在高级参数把 `Repetition Penalty` 调到 `1.1`、关闭 `Condition on previous text`，也可直接开启 LLM 后处理自动清理。
- **国内下载 HuggingFace 模型慢**：在 `.env` 中配置 `HF_ENDPOINT=https://hf-mirror.com`；Qwen3-ASR 还可设置 `QWEN3_ASR_SOURCE=modelscope` 切换魔搭高速源。
- **思考型大模型翻译超时**：在高级参数或 `.env` 中调大「单批超时时间」（或填 `0` 不限），超长视频可把「单批字幕条数」设为 `30–50`。
- **更换显卡或更新 `.env` 后刷新配置**：运行 `./setup.sh --reconfigure`（Windows 为 `.\setup.ps1 -Reconfigure`）即可重新检测硬件并更新 `config.local.json5`。
