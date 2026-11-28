from dataclasses import dataclass
import json
import os
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TranscriptionPreset:
    name: str
    description: str
    values: Dict[str, Any]
    is_custom: bool = False
    name_en: str = ""
    description_en: str = ""


DEFAULT_PRESET_NAME = "自定义（使用 config.json5 默认配置）"
DEFAULT_PRESET_NAME_EN = "Default (use config.json5 / local settings)"
CUSTOM_PRESET_PREFIX = "[自定义] "
CUSTOM_PRESET_PREFIX_EN = "[Custom] "

DEFAULT_USER_PRESETS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "user_presets.json",
)

# Keys that must NEVER be persisted into preset files
FORBIDDEN_PRESET_KEYS = {"llm_api_key", "api_key", "auth_token"}

BUILTIN_PRESETS: List[TranscriptionPreset] = [
    TranscriptionPreset(
        name="通用中文视频 / 网课（高精度字幕）",
        name_en="General Chinese Video / Lecture (High Accuracy)",
        description="适合清晰中文口播、网课、纪录片：使用 Qwen3-ASR-1.7B + TEN-VAD 跳过静音 + MMS-FA 词级精准对齐。",
        description_en="Best for clear Chinese speech, lectures, and documentaries: Qwen3-ASR-1.7B + TEN-VAD (skip gaps) + MMS-FA word-level alignment.",
        values={
            "model": "qwen3-asr-1.7b",
            "language": "Chinese",
            "task": "transcribe",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 5,
            "vad_max_merge_size": 25,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "mms-fa",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="多语种极速转写（Whisper Large-v3-Turbo）",
        name_en="Fast Multilingual Transcription (Whisper Large-v3-Turbo)",
        description="适合追求速度的常规音视频：Large-v3-Turbo 速度提升 2–3 倍，自动识别语种并开启静音幻觉过滤。",
        description_en="Great speed/quality balance for general videos: 2–3x faster Large-v3-Turbo with auto language detection and hallucination filtering.",
        values={
            "model": "large-v3-turbo",
            "language": None,
            "task": "transcribe",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 5,
            "vad_max_merge_size": 30,
            "word_timestamps": True,
            "highlight_words": False,
            "alignment": "none",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="带 BGM 解说 / 影视剧 / 动漫（抗音乐幻觉）",
        name_en="BGM Commentary / Drama / Anime (Vocal Isolation)",
        description="适合含背景音乐、配乐、插曲的视频：先用 Mel-Band RoFormer 提取纯净人声，再配合 Whisper Large-v3 与抗复读参数识别。",
        description_en="Ideal for videos with background music: separates vocals via Mel-Band RoFormer first, then transcribes with Whisper Large-v3 + anti-repetition.",
        values={
            "model": "large-v3",
            "language": None,
            "task": "transcribe",
            "vocal_isolation": "mel-band-roformer",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 4,
            "vad_max_merge_size": 25,
            "word_timestamps": True,
            "highlight_words": False,
            "alignment": "mms-fa",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="重度配乐电影 / 游戏实况（最强人声分离）",
        name_en="Heavy Soundtrack Movie / Gameplay (BS-RoFormer)",
        description="适合背景音/爆炸音效/音乐极响的影视与游戏录屏：使用最高分离度的 BS-RoFormer 预处理 + Large-v3 + MMS-FA。",
        description_en="For loud SFX/soundtracks in movies and gameplay: strongest BS-RoFormer vocal separation + Whisper Large-v3 + MMS-FA.",
        values={
            "model": "large-v3",
            "language": None,
            "task": "transcribe",
            "vocal_isolation": "bs-roformer",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 4,
            "vad_max_merge_size": 25,
            "word_timestamps": True,
            "highlight_words": False,
            "alignment": "mms-fa",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="嘈杂环境录音 / 街采 / 会议底噪（降噪优先）",
        name_en="Noisy Recording / Street Interview (Denoise First)",
        description="适合无音乐但电流声、风扇声、环境底噪明显的录音：先用 Mel-Band RoFormer Denoise 降噪，再用 Qwen3-ASR-1.7B 识别。",
        description_en="For recordings with hum, fan noise, or ambient chatter: Mel-Band RoFormer Denoise + Qwen3-ASR-1.7B + MMS-FA.",
        values={
            "model": "qwen3-asr-1.7b",
            "language": "Chinese",
            "task": "transcribe",
            "vocal_isolation": "mel-band-roformer-denoise",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 5,
            "vad_max_merge_size": 25,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "mms-fa",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="纯英文视频 / 播客 / 演讲（Parakeet 极准极速）",
        name_en="English Video / Podcast / Talk (Parakeet-TDT v2)",
        description="专为纯英文内容打造：NVIDIA Parakeet-TDT-0.6B-v2 原生自带精准词时间轴与标点，配合 18 秒 TEN-VAD 分段极快极稳。",
        description_en="Purpose-built for English: NVIDIA Parakeet-TDT-0.6B-v2 delivers native word timestamps, punctuation, and virtually zero hallucination loops.",
        values={
            "model": "parakeet-tdt-0.6b-v2",
            "language": "English",
            "task": "transcribe",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 4,
            "vad_max_merge_size": 18,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "none",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="多人访谈 / 会议录像（自动分说话人）",
        name_en="Multi-Speaker Interview / Meeting (Diarization)",
        description="适合多人对话与访谈：Qwen3-ASR-1.7B + MMS-FA 词级对齐 + sherpa-onnx 说话人分离（开箱即用；若已配置 HF Token 也可切换 GPU 版 pyannote-3.1）。",
        description_en="For multi-speaker conversations: Qwen3-ASR-1.7B + MMS-FA word alignment + sherpa-onnx speaker diarization out of the box (optionally switch to GPU pyannote-3.1 with an HF token).",
        values={
            "model": "qwen3-asr-1.7b",
            "language": "Chinese",
            "task": "transcribe",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 5,
            "vad_max_merge_size": 25,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "mms-fa",
            "diarization": True,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="外语视频翻译为英文字幕（Whisper 翻译）",
        name_en="Foreign Video -> English Subtitles (Whisper Translate)",
        description="将中文、日语等非英文视频直接翻译为英文字幕：使用 Whisper Large-v3 的 translate 任务 + TEN-VAD 跳过静音。",
        description_en="Directly translate non-English audio into English subtitles using Whisper Large-v3 translate mode + TEN-VAD.",
        values={
            "model": "large-v3",
            "language": None,
            "task": "translate",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 5,
            "vad_max_merge_size": 30,
            "word_timestamps": True,
            "highlight_words": False,
            "alignment": "none",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="中英日韩粤 CPU 极速识别（SenseVoice-Small）",
        name_en="Ultra-Fast CJK / EN on CPU (SenseVoice-Small)",
        description="适合无独显、低显存或追求极速的中文/粤语/英文/日语/韩语音频：SenseVoice-Small (ONNX) 无需 GPU 也能达 10–15x 实时速度，自带标点与逆文本正则化。",
        description_en="Blazing-fast 10–15x realtime CPU ONNX recognition for Chinese, Cantonese, English, Japanese, and Korean with built-in punctuation & ITN.",
        values={
            "model": "sensevoice-small",
            "language": None,
            "task": "transcribe",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 4,
            "vad_max_merge_size": 20,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "none",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="欧洲 25 语种极准转写（Parakeet-TDT v3）",
        name_en="25 European Languages (Parakeet-TDT v3)",
        description="适合英/德/法/西/意/俄/荷/波兰等 25 种欧洲语言：NVIDIA Parakeet-TDT-0.6B-v3 自带词级时间轴与标点，几乎无 Whisper 复读幻觉。",
        description_en="Accurate transcription across 25 European languages (EN/DE/FR/ES/IT/RU/NL/PL...) with native word timestamps and virtually no repetition loops.",
        values={
            "model": "parakeet-tdt-0.6b-v3",
            "language": None,
            "task": "transcribe",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 4,
            "vad_max_merge_size": 18,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "none",
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="日语视频 / 播客 / 访谈（Kotoba-Whisper v2.0）",
        name_en="Japanese Video / Podcast (Kotoba-Whisper v2.0)",
        description="专为日语优化的 Kotoba-Whisper v2.0：速度比 Large-v3 快约 6 倍，配合 15 秒分段与关闭上文关联（官方推荐设置）+ MMS-FA 精准对齐。",
        description_en="Japanese-specialized Kotoba-Whisper v2.0 (~6x faster than Large-v3) with official 15s chunking, condition_on_previous_text=False, and MMS-FA alignment.",
        values={
            "model": "kotoba-whisper-v2.0",
            "language": "Japanese",
            "task": "transcribe",
            "vocal_isolation": "none",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 4,
            "vad_max_merge_size": 15,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "mms-fa",
            "condition_on_previous_text": False,
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.05,
            "no_repeat_ngram_size": 0,
        },
    ),
    TranscriptionPreset(
        name="日语动漫 / 声优 / 广播剧（Anime-Whisper + 人声分离）",
        name_en="Japanese Anime / VTuber / Drama (Anime-Whisper)",
        description="基于 5,300 小时动漫声优语料微调的 Anime-Whisper，配合 Mel-Band RoFormer 去除 BGM 与 15 秒分段，擅长二次元台词与自然口语。",
        description_en="Anime-Whisper fine-tuned on ~5,300h of anime & voice-acting audio + Mel-Band RoFormer vocal isolation for anime, VTuber streams, and drama CDs.",
        values={
            "model": "anime-whisper",
            "language": "Japanese",
            "task": "transcribe",
            "vocal_isolation": "mel-band-roformer",
            "vad": "ten-vad-skip-gaps",
            "vad_merge_window": 4,
            "vad_max_merge_size": 15,
            "word_timestamps": False,
            "highlight_words": False,
            "alignment": "mms-fa",
            "condition_on_previous_text": False,
            "diarization": False,
            "diarization_backend": "sherpa-onnx",
            "diarization_speakers": 0,
            "include_speaker_in_subtitles": False,
            "hallucination_silence_threshold": 2.0,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 0,
        },
    ),
]

BUILTIN_PRESET_MAP: Dict[str, TranscriptionPreset] = {p.name: p for p in BUILTIN_PRESETS}
# Backward-compatible alias
PRESET_MAP = BUILTIN_PRESET_MAP


def get_user_presets_path(presets_path: Optional[str] = None) -> str:
    return presets_path or os.environ.get("WHISPER_WEBUI_PRESETS_PATH") or DEFAULT_USER_PRESETS_PATH


def normalize_custom_preset_name(raw_name: str) -> str:
    cleaned = (raw_name or "").strip()
    if cleaned.startswith(CUSTOM_PRESET_PREFIX):
        cleaned = cleaned[len(CUSTOM_PRESET_PREFIX):].strip()
    if not cleaned:
        raise ValueError("预设名称不能为空。")
    if cleaned == DEFAULT_PRESET_NAME or cleaned in BUILTIN_PRESET_MAP:
        raise ValueError(f"“{cleaned}”为内置预设名称，请换一个自定义名称。")
    return CUSTOM_PRESET_PREFIX + cleaned


def is_custom_preset_name(name: Optional[str]) -> bool:
    return bool(name and name.startswith(CUSTOM_PRESET_PREFIX))


def _sanitize_values(values: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in values.items():
        if k in FORBIDDEN_PRESET_KEYS:
            continue
        if k == "language" and (v == "自动检测" or v == ""):
            clean[k] = None
        else:
            clean[k] = v
    return clean


def load_custom_presets(presets_path: Optional[str] = None) -> List[TranscriptionPreset]:
    path = get_user_presets_path(presets_path)
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        print(f"[Presets] Failed to read {path}: {exc}")
        return []

    items = data.get("presets", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    loaded: List[TranscriptionPreset] = []
    for entry in items:
        if not isinstance(entry, dict) or not entry.get("name"):
            continue
        raw_name = str(entry["name"]).strip()
        display_name = raw_name if raw_name.startswith(CUSTOM_PRESET_PREFIX) else CUSTOM_PRESET_PREFIX + raw_name
        loaded.append(
            TranscriptionPreset(
                name=display_name,
                description=str(entry.get("description") or "用户自定义预设"),
                values=_sanitize_values(entry.get("values") or {}),
                is_custom=True,
            )
        )
    return loaded


def _write_custom_presets(presets: List[TranscriptionPreset], presets_path: Optional[str] = None) -> None:
    path = get_user_presets_path(presets_path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "presets": [
            {
                "name": p.name,
                "description": p.description,
                "values": _sanitize_values(p.values),
            }
            for p in presets
        ]
    }
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def save_custom_preset(
    name: str,
    values: Dict[str, Any],
    description: str = "",
    presets_path: Optional[str] = None,
) -> TranscriptionPreset:
    """
    Create or overwrite a custom preset in `user_presets.json`.
    Built-in presets cannot be overwritten.
    """
    display_name = normalize_custom_preset_name(name)
    sanitized = _sanitize_values(values)
    desc_text = (description or "").strip() or "用户自定义配置预设"

    new_preset = TranscriptionPreset(
        name=display_name,
        description=desc_text,
        values=sanitized,
        is_custom=True,
    )

    existing = load_custom_presets(presets_path)
    updated: List[TranscriptionPreset] = []
    replaced = False
    for item in existing:
        if item.name == display_name:
            updated.append(new_preset)
            replaced = True
        else:
            updated.append(item)
    if not replaced:
        updated.append(new_preset)

    _write_custom_presets(updated, presets_path)
    return new_preset


def copy_preset_as_custom(
    source_preset_name: Optional[str],
    new_name: Optional[str],
    app_config,
    available_models: Optional[List[str]] = None,
    description: Optional[str] = None,
    presets_path: Optional[str] = None,
) -> TranscriptionPreset:
    """
    Clone any built-in preset, custom preset, or the default config into a new editable custom preset.
    If `new_name` is empty, automatically derives `<source> - 副本`.
    """
    _, resolved_vals = resolve_preset_values(
        source_preset_name, app_config, available_models=available_models, presets_path=presets_path
    )

    all_map = get_all_presets_map(presets_path)
    src_obj = all_map.get(source_preset_name or "")

    target_raw = (new_name or "").strip()
    if not target_raw:
        base_label = (source_preset_name or "默认配置").strip()
        if base_label.startswith(CUSTOM_PRESET_PREFIX):
            base_label = base_label[len(CUSTOM_PRESET_PREFIX):].strip()
        if base_label == DEFAULT_PRESET_NAME:
            base_label = "默认配置"
        candidate = f"{base_label} - 副本"
        existing_names = {p.name for p in load_custom_presets(presets_path)}
        idx = 2
        while (CUSTOM_PRESET_PREFIX + candidate) in existing_names:
            candidate = f"{base_label} - 副本{idx}"
            idx += 1
        target_raw = candidate

    desc = (description or "").strip()
    if not desc:
        if src_obj is not None:
            desc = f"复制自「{src_obj.name}」：{src_obj.description}"
        else:
            desc = "复制自默认配置的用户自定义预设"

    return save_custom_preset(target_raw, resolved_vals, description=desc, presets_path=presets_path)


def delete_custom_preset(name: Optional[str], presets_path: Optional[str] = None) -> bool:
    if not is_custom_preset_name(name):
        raise ValueError("只能删除「[自定义]」预设，内置预设不可删除。")
    existing = load_custom_presets(presets_path)
    remaining = [p for p in existing if p.name != name]
    if len(remaining) == len(existing):
        return False
    _write_custom_presets(remaining, presets_path)
    return True


def get_all_presets_map(presets_path: Optional[str] = None) -> Dict[str, TranscriptionPreset]:
    merged: Dict[str, TranscriptionPreset] = dict(BUILTIN_PRESET_MAP)
    for p in load_custom_presets(presets_path):
        merged[p.name] = p
    return merged


def get_preset_names(presets_path: Optional[str] = None) -> List[str]:
    custom_names = [p.name for p in load_custom_presets(presets_path)]
    builtin_names = [p.name for p in BUILTIN_PRESETS]
    return [DEFAULT_PRESET_NAME] + custom_names + builtin_names


def get_preset_display_label(preset: TranscriptionPreset, ui_lang: str = "zh") -> str:
    is_en = (ui_lang or "").strip().lower().startswith("en")
    if is_en:
        if preset.name_en:
            return preset.name_en
        if preset.is_custom and preset.name.startswith(CUSTOM_PRESET_PREFIX):
            return CUSTOM_PRESET_PREFIX_EN + preset.name[len(CUSTOM_PRESET_PREFIX):]
    return preset.name


def get_preset_choices(ui_lang: str = "zh", presets_path: Optional[str] = None) -> List[Tuple[str, str]]:
    """
    Return `(display_label, canonical_value)` tuples for Gradio Dropdown so switching
    between 中文 and English updates all preset labels immediately while preserving
    canonical preset identifiers.
    """
    is_en = (ui_lang or "").strip().lower().startswith("en")
    default_label = DEFAULT_PRESET_NAME_EN if is_en else DEFAULT_PRESET_NAME
    choices: List[Tuple[str, str]] = [(default_label, DEFAULT_PRESET_NAME)]
    for p in load_custom_presets(presets_path):
        choices.append((get_preset_display_label(p, ui_lang), p.name))
    for p in BUILTIN_PRESETS:
        choices.append((get_preset_display_label(p, ui_lang), p.name))
    return choices


def resolve_preset_values(
    preset_name: Optional[str],
    app_config,
    available_models: Optional[List[str]] = None,
    presets_path: Optional[str] = None,
    ui_lang: str = "zh",
) -> Tuple[str, Dict[str, Any]]:
    """
    Return `(description_markdown, resolved_values_dict)` for the given preset name
    (supporting both built-in and saved custom presets), falling back safely to `app_config`.
    """
    is_en = (ui_lang or "").strip().lower().startswith("en")
    base = {
        "model": app_config.default_model_name,
        "language": app_config.language,
        "task": app_config.task,
        "vocal_isolation": app_config.vocal_isolation,
        "vad": app_config.default_vad,
        "vad_merge_window": app_config.vad_merge_window,
        "vad_max_merge_size": app_config.vad_max_merge_size,
        "vad_padding": app_config.vad_padding,
        "vad_prompt_window": app_config.vad_prompt_window,
        "vad_initial_prompt_mode": (app_config.vad_initial_prompt_mode or "prepend_first_segment").strip(),
        "word_timestamps": app_config.word_timestamps,
        "highlight_words": app_config.highlight_words,
        "alignment": app_config.alignment,
        "initial_prompt": app_config.initial_prompt or "",
        "hotwords": app_config.hotwords or "",
        "beam_size": app_config.beam_size,
        "temperature": app_config.temperature,
        "condition_on_previous_text": app_config.condition_on_previous_text,
        "hallucination_silence_threshold": app_config.hallucination_silence_threshold,
        "repetition_penalty": app_config.repetition_penalty,
        "no_repeat_ngram_size": app_config.no_repeat_ngram_size,
        "diarization": app_config.diarization,
        "diarization_backend": app_config.diarization_backend,
        "diarization_speakers": app_config.diarization_speakers,
        "diarization_min_speakers": app_config.diarization_min_speakers,
        "diarization_max_speakers": app_config.diarization_max_speakers,
        "include_speaker_in_subtitles": app_config.include_speaker_in_subtitles,
        "llm_postprocess": app_config.llm_postprocess,
        "llm_task": app_config.llm_task,
        "llm_target_language": app_config.llm_target_language,
        "llm_api_base_url": app_config.llm_api_base_url or "",
        "llm_model": app_config.llm_model or "gpt-4o-mini",
        "llm_prompt": app_config.llm_prompt or "",
        "llm_timeout": app_config.llm_timeout,
        "llm_batch_size": app_config.llm_batch_size,
    }

    preset = get_all_presets_map(presets_path).get(preset_name or "")
    if preset is None:
        if is_en:
            desc = "> Using `config.json5` / `config.local.json5` defaults. Pick a built-in or custom preset above, or save your own below."
        else:
            desc = "> 当前使用 `config.json5` / `config.local.json5` 默认配置，可在上方下拉框选择内置或自定义预设，或在下方保存自己的预设。"
        return desc, base

    merged = dict(base)
    merged.update(preset.values)

    if available_models is not None and merged["model"] not in available_models:
        merged["model"] = app_config.default_model_name

    display_name = get_preset_display_label(preset, ui_lang)
    display_desc = (preset.description_en or preset.description) if is_en else preset.description
    if is_en:
        tag = "Custom Preset" if preset.is_custom else "Built-in Preset"
        desc = f"> **Applied {tag}: {display_name}** — {display_desc}"
    else:
        tag = "自定义预设" if preset.is_custom else "内置预设"
        desc = f"> **已应用{tag}：{display_name}** — {display_desc}"
    return desc, merged
