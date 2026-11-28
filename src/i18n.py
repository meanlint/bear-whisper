"""
Bilingual (Chinese / English) UI copy and labels for Bear Whisper 📊.
"""

from typing import Dict

UI_LANGUAGES = ["中文", "English"]

COLOR_THEMES = [
    ("bear-amber", "🐻 暖熊琥珀", "🐻 Bear Amber"),
    ("ocean-blue", "🌊 深海蔚蓝", "🌊 Ocean Blue"),
    ("forest-emerald", "🌲 森林翠绿", "🌲 Forest Emerald"),
    ("violet-nebula", "🔮 紫罗兰星云", "🔮 Violet Nebula"),
    ("rose-sakura", "🌸 樱花粉霞", "🌸 Rose Sakura"),
    ("monochrome-ink", "🖤 极简墨黑", "🖤 Monochrome Ink"),
]


def get_color_theme_choices(ui_lang: str = "zh"):
    is_en = (ui_lang or "").strip().lower().startswith("en")
    return [(en if is_en else zh, key) for key, zh, en in COLOR_THEMES]


TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "zh": {
        "header_md": (
            "# 🐻 📊 Bear Whisper\n"
            "多引擎高精度语音转写与字幕工作台 — 集成 **Faster-Whisper / Distil-Whisper / Qwen3-ASR / Parakeet-TDT (v2/v3) / SenseVoice** + "
            "**TEN-VAD** + **RoFormer 人声分离** + **Meta MMS-FA 词级对齐** + **双后端说话人分离** + **自定义 LLM 校对/翻译**（{max_len_note}）"
        ),
        "max_len_limited": "当前单文件时长上限：{sec} 秒",
        "max_len_unlimited": "本地模式：无音频时长限制",
        "lang_label": "🌐 界面语言 / Language",
        "color_theme_label": "🎨 配色主题",
        "theme_btn": "🌓 切换明/暗模式",
        "auto_detect_label": "自动检测",
        "tab_simple": "⚡ 快速转写（推荐）",
        "tab_full": "🎛️ 完整高级参数",
        "tab_extra": "✨ 字幕后处理（已有 JSON / SRT）",
        "tab_stats": "📊 运行统计与硬件概览",
        # Preset controls
        "simple_preset_label": "🎯 场景预设（选择后自动填充最佳参数，仍可手动微调）",
        "full_preset_label": "🎯 场景预设（一键同步所有常用与高级参数）",
        "preset_name_label": "自定义预设名称",
        "preset_desc_label": "预设备注说明（可选）",
        "preset_save_simple": "💾 保存当前参数为自定义预设",
        "preset_save_full": "💾 保存当前高级参数为自定义预设",
        "preset_copy": "📋 复制当前选中预设为自定义预设",
        "preset_del": "🗑️ 删除当前自定义预设",
        # Inputs & outputs
        "files_label": "上传音视频文件（支持批量上传）",
        "url_label": "视频 / 音频链接（YouTube、B站等，支持 yt-dlp）",
        "mic_label": "麦克风实时录音",
        "model_label": "识别模型",
        "model_info": "中文推荐 qwen3-asr-1.7b / large-v3 / sensevoice-small；日语推荐 kotoba-whisper-v2.0 / anime-whisper；英文推荐 parakeet-tdt-0.6b-v2 / distil-large-v3.5；欧洲25语种推荐 parakeet-tdt-0.6b-v3",
        "audio_lang_label": "音频语种",
        "audio_lang_info": "已知语种建议手动指定，比自动检测更稳",
        "task_label": "任务类型",
        "task_info": "transcribe=原语种转写；translate=译为英文（仅 Whisper）",
        "vocal_label": "人声分离 / 降噪（RoFormer）",
        "vocal_info": "干净人声保持 none；带 BGM 选 mel-band-roformer / bs-roformer；纯底噪选 denoise",
        "vad_label": "语音活动检测（VAD）",
        "vad_info": "视频强烈建议 ten-vad-skip-gaps 跳过静音与片头片尾",
        "merge_win_label": "VAD 合并间隔（秒）",
        "max_merge_label": "VAD 最大分段时长（秒）",
        "word_ts_label": "词级时间戳（Word Timestamps）",
        "highlight_label": "字幕逐词高亮（下划线）",
        "alignment_label": "词级强制对齐（Meta MMS-FA）",
        "alignment_info": "做精准压制字幕或多人对话分人时建议选 mms-fa",
        "diar_label": "启用说话人分离",
        "diar_backend_label": "说话人分离后端",
        "diar_backend_info": "auto（推荐）：检测到 HF Token 自动用 pyannote-3.1，否则自动用 sherpa-onnx",
        "diar_spk_label": "说话人数（0=自动）",
        "include_spk_label": "在字幕（SRT/VTT）中写入说话人标签（如 (SPEAKER_00)；取消勾选则仅按换人分句，JSON 仍保留说话人）",
        "llm_simple_label": "启用自定义 API 字幕后处理（校对 / 翻译 / 清理幻觉重复；读取 .env 或 config.json5）",
        "llm_full_label": "启用 LLM 字幕后处理（严格保留时间轴，自动清理复读幻觉与错词）",
        "llm_task_label": "LLM 处理模式",
        "llm_task_info": "proofread=原语种校对；translate=翻译为目标语言；bilingual=双语字幕（译文+原文）",
        "llm_lang_label": "翻译目标语言（支持自定义输入）",
        "llm_url_label": "API Base URL（如 https://api.deepseek.com/v1 或 http://127.0.0.1:11434/v1）",
        "llm_key_label": "API Key（留空则读取环境变量或本地无鉴权接口）",
        "llm_model_label": "模型名称（如 deepseek-chat / gemini-2.5-flash / qwen2.5:7b）",
        "llm_prompt_label": "附加校对 / 翻译要求或术语表（可选）",
        "llm_timeout_label": "单批超时时间（秒，0=不限；默认流式 300s）",
        "llm_batch_label": "单批字幕条数（0=整份一次发送；>0=分批并附带前文已处理记录）",
        "submit_simple": "🚀 开始转写",
        "submit_full": "🚀 开始完整转写",
        "submit_extra": "✨ 开始后处理",
        "out_files_label": "下载结果文件（SRT / VTT / TXT / JSON）",
        "out_text_label": "纯文本转写结果",
        "out_vtt_label": "字幕预览（VTT）",
        "out_stats_empty": "📊 **本次转写统计**：完成一次转写或字幕后处理后，将在此显示音频时长、字幕条数、字数、耗时与加速比（RTF）。",
        "extra_intro": "无需重新识别音视频：上传已有字幕（JSON / SRT）即可单独执行 **自定义 LLM API 校对 / 翻译 / 双语字幕 / 清理幻觉重复**（仅做 LLM 处理时无需上传原音视频）；若需 **MMS-FA 对齐** 或 **说话人分离**，请同时上传原音视频。",
        "extra_audio_label": "上传原音视频文件（单文件，仅做 LLM 翻译可留空）",
        "extra_sub_label": "上传已有 JSON / SRT 字幕文件",
        "stats_refresh_btn": "🔄 刷新统计与硬件状态",
        "stats_clear_btn": "🧹 清空本次会话记录",
        "stats_intro": "## 📊 Bear Whisper 运行统计与硬件概览\n实时查看本机硬件加速方案、模型引擎与当前会话的转写性能指标。",
    },
    "en": {
        "header_md": (
            "# 🐻 📊 Bear Whisper\n"
            "Multi-Engine ASR & Subtitle Studio — Powered by **Faster-Whisper / Distil-Whisper / Qwen3-ASR / Parakeet-TDT (v2/v3) / SenseVoice** + "
            "**TEN-VAD** + **RoFormer Vocal Isolation** + **Meta MMS-FA Alignment** + **Dual-Backend Diarization** + **Custom LLM Post-Processing** ({max_len_note})"
        ),
        "max_len_limited": "Max file duration: {sec}s",
        "max_len_unlimited": "Local mode: unlimited audio length",
        "lang_label": "🌐 Language / 界面语言",
        "color_theme_label": "🎨 Color Theme",
        "theme_btn": "🌓 Toggle Light / Dark Mode",
        "auto_detect_label": "Auto Detect",
        "tab_simple": "⚡ Quick Transcribe",
        "tab_full": "🎛️ Advanced Settings",
        "tab_extra": "✨ Subtitle Post-Process (JSON / SRT)",
        "tab_stats": "📊 Stats & Hardware",
        # Preset controls
        "simple_preset_label": "🎯 Scenario Preset (auto-fills recommended parameters, still editable)",
        "full_preset_label": "🎯 Scenario Preset (syncs all basic & advanced parameters)",
        "preset_name_label": "Custom Preset Name",
        "preset_desc_label": "Preset Description (optional)",
        "preset_save_simple": "💾 Save Current Settings as Custom Preset",
        "preset_save_full": "💾 Save All Advanced Settings as Custom Preset",
        "preset_copy": "📋 Duplicate Selected Preset as Custom",
        "preset_del": "🗑️ Delete Current Custom Preset",
        # Inputs & outputs
        "files_label": "Upload Audio / Video Files (batch supported)",
        "url_label": "Video / Audio URL (YouTube, Bilibili, etc. via yt-dlp)",
        "mic_label": "Microphone Recording",
        "model_label": "Recognition Model",
        "model_info": "ZH: qwen3-asr-1.7b / large-v3 / sensevoice-small; JA: kotoba-whisper-v2.0 / anime-whisper; EN: parakeet-tdt-0.6b-v2 / distil-large-v3.5; 25 EU: parakeet-tdt-0.6b-v3",
        "audio_lang_label": "Spoken Language",
        "audio_lang_info": "Specifying a known language is more reliable than auto-detect",
        "task_label": "Task",
        "task_info": "transcribe = original language; translate = English translation (Whisper only)",
        "vocal_label": "Vocal Isolation / Denoise (RoFormer)",
        "vocal_info": "Clean speech: none; BGM: mel-band-roformer / bs-roformer; Noise: denoise",
        "vad_label": "Voice Activity Detection (VAD)",
        "vad_info": "ten-vad-skip-gaps is strongly recommended for videos",
        "merge_win_label": "VAD Merge Window (s)",
        "max_merge_label": "VAD Max Segment Length (s)",
        "word_ts_label": "Word Timestamps",
        "highlight_label": "Highlight Spoken Words (underline)",
        "alignment_label": "Word-Level Forced Alignment (Meta MMS-FA)",
        "alignment_info": "Recommended for frame-accurate subtitles or multi-speaker turns",
        "diar_label": "Enable Speaker Diarization",
        "diar_backend_label": "Diarization Backend",
        "diar_backend_info": "auto (recommended): uses pyannote-3.1 when HF token is set, otherwise sherpa-onnx",
        "diar_spk_label": "Speakers (0 = auto)",
        "include_spk_label": "Write speaker labels like (SPEAKER_00) into SRT/VTT (uncheck to split turns cleanly while keeping speaker metadata in JSON)",
        "llm_simple_label": "Enable Custom LLM Post-Processing (Proofread / Translate / Hallucination Cleanup via .env or config)",
        "llm_full_label": "Enable LLM Subtitle Post-Processing (preserves timestamps, removes repetition hallucinations)",
        "llm_task_label": "LLM Mode",
        "llm_task_info": "proofread = refine original; translate = target language; bilingual = translation + original",
        "llm_lang_label": "Target Language (custom input allowed)",
        "llm_url_label": "API Base URL (e.g. https://api.deepseek.com/v1 or http://127.0.0.1:11434/v1)",
        "llm_key_label": "API Key (leave blank to use env var or keyless local endpoint)",
        "llm_model_label": "Model Name (e.g. deepseek-chat / gemini-2.5-flash / qwen2.5:7b)",
        "llm_prompt_label": "Extra Instructions / Glossary (optional)",
        "llm_timeout_label": "Batch Timeout (seconds, 0 = unlimited; default 300s streaming)",
        "llm_batch_label": "Batch Size (0 = full subtitle in one shot; >0 = batched with rolling history)",
        "submit_simple": "🚀 Start Transcription",
        "submit_full": "🚀 Start Full Transcription",
        "submit_extra": "✨ Run Post-Processing",
        "out_files_label": "Download Outputs (SRT / VTT / TXT / JSON)",
        "out_text_label": "Plain Transcript",
        "out_vtt_label": "Subtitle Preview (VTT)",
        "out_stats_empty": "📊 **Run Statistics**: After completing a transcription or post-processing job, audio duration, segment count, character count, elapsed time, and speedup (RTF) will appear here.",
        "extra_intro": "No re-transcription needed: upload an existing JSON or SRT subtitle to run **Custom LLM Proofreading / Translation / Bilingual Subtitles / Hallucination Cleanup** (audio upload is optional for LLM-only mode). Upload the source audio/video if enabling **MMS-FA alignment** or **Speaker Diarization**.",
        "extra_audio_label": "Source Audio / Video (single file; optional for LLM-only mode)",
        "extra_sub_label": "Existing JSON / SRT Subtitle File",
        "stats_refresh_btn": "🔄 Refresh Stats & Hardware",
        "stats_clear_btn": "🧹 Clear Session History",
        "stats_intro": "## 📊 Bear Whisper Stats & Hardware Overview\nLive view of your detected hardware accelerator, active engine, and transcription metrics for this session.",
    },
}


def tr(lang: str, key: str, **kwargs) -> str:
    code = "en" if (lang or "").strip().lower().startswith("en") else "zh"
    text = TRANSLATIONS[code].get(key, TRANSLATIONS["zh"].get(key, key))
    return text.format(**kwargs) if kwargs else text
