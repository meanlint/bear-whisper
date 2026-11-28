import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.config import ModelConfig
from src.hooks.progressListener import ProgressListener
from src.languages import LANGUAGES, get_language_from_name
from src.modelCache import ModelCache
from src.prompts.abstractPromptStrategy import AbstractPromptStrategy
from src.utils import format_timestamp
from src.whisper.abstractWhisperContainer import (
    AbstractWhisperCallback,
    AbstractWhisperContainer,
)

QWEN3_ASR_PRESETS = {
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
}

DEFAULT_QWEN3_MODEL_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "qwen3-asr",
)


def download_qwen3_model(
    model_id: str,
    cache_dir: Optional[str] = None,
    source: Optional[str] = None,
) -> str:
    """
    Resolve a Qwen3-ASR model to a local directory.
    Defaults to global HuggingFace (`QWEN3_ASR_SOURCE=huggingface`), with optional
    ModelScope mirror (`QWEN3_ASR_SOURCE=modelscope`) for faster downloads in Mainland China.
    """
    if model_id and os.path.isdir(model_id):
        return model_id

    target_cache = cache_dir or DEFAULT_QWEN3_MODEL_ROOT
    os.makedirs(target_cache, exist_ok=True)

    effective_source = (source or os.environ.get("QWEN3_ASR_SOURCE", "huggingface")).strip().lower()

    if effective_source == "modelscope":
        try:
            from modelscope import snapshot_download as ms_snapshot_download

            print(f"[Qwen3-ASR] Downloading '{model_id}' from ModelScope -> {target_cache} ...")
            local_dir = ms_snapshot_download(model_id, cache_dir=target_cache)
            print(f"[Qwen3-ASR] ModelScope model ready at {local_dir}")
            return local_dir
        except Exception as exc:
            print(f"[Qwen3-ASR] ModelScope download failed ({exc}); falling back to HuggingFace...")

    from huggingface_hub import snapshot_download as hf_snapshot_download

    print(f"[Qwen3-ASR] Downloading '{model_id}' from HuggingFace -> {target_cache} ...")
    local_dir = hf_snapshot_download(repo_id=model_id, cache_dir=target_cache)
    print(f"[Qwen3-ASR] HuggingFace model ready at {local_dir}")
    return local_dir

QWEN3_SUPPORTED_LANGUAGES = [
    "Chinese", "English", "Cantonese", "Arabic", "German", "French",
    "Spanish", "Portuguese", "Indonesian", "Italian", "Korean", "Russian",
    "Thai", "Vietnamese", "Japanese", "Turkish", "Hindi", "Malay",
    "Dutch", "Swedish", "Danish", "Finnish", "Polish", "Czech",
    "Filipino", "Persian", "Greek", "Romanian", "Hungarian", "Macedonian",
]
_SUPPORTED_LOWER_MAP = {name.lower(): name for name in QWEN3_SUPPORTED_LANGUAGES}
_CODE_TO_QWEN_LANG = {
    "zh": "Chinese",
    "yue": "Cantonese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "ar": "Arabic",
    "id": "Indonesian",
    "th": "Thai",
    "vi": "Vietnamese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "tl": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}

# Split sentences on terminal punctuation while keeping punctuation attached
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\.])\s+")
_CJK_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？])(?=[^\s”’\"')\]】》])")


def normalize_qwen_language(language: Optional[str]) -> Optional[str]:
    """
    Map a Whisper language name or ISO code (e.g. 'chinese', 'zh', 'Cantonese', 'ja')
    to a canonical Qwen3-ASR language name, or None for auto-detection.
    """
    if not language:
        return None
    norm = language.strip().lower()
    if not norm:
        return None
    if norm in _SUPPORTED_LOWER_MAP:
        return _SUPPORTED_LOWER_MAP[norm]
    if norm in _CODE_TO_QWEN_LANG:
        return _CODE_TO_QWEN_LANG[norm]

    lang_obj = get_language_from_name(norm)
    if lang_obj is not None:
        if lang_obj.code in _CODE_TO_QWEN_LANG:
            return _CODE_TO_QWEN_LANG[lang_obj.code]
        if lang_obj.name.lower() in _SUPPORTED_LOWER_MAP:
            return _SUPPORTED_LOWER_MAP[lang_obj.name.lower()]
    return None


def qwen_language_to_code(qwen_lang: Optional[str]) -> Optional[str]:
    """
    Map a Qwen3-ASR detected language string (e.g. 'Chinese' or 'Chinese,English')
    back to a standard Whisper language code (e.g. 'zh', 'en', 'ja').
    """
    if not qwen_lang:
        return None
    primary = qwen_lang.split(",")[0].strip().lower()
    if not primary:
        return None
    if primary == "cantonese":
        return "zh"
    if primary == "filipino":
        return "tl"
    for lang in LANGUAGES:
        if lang.name.lower() == primary or lang.code == primary:
            return lang.code
    return primary


def split_text_to_timed_segments(text: str, duration: float) -> List[Dict[str, Any]]:
    """
    Split a chunk's transcribed text into sentence-level subtitle segments with
    character-length-proportional timestamps across `[0, duration]`.
    (Can be further refined to ~30ms word accuracy with Forced Alignment = mms-fa.)
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    # First split after CJK terminal punctuation with no space, then on whitespace after punctuation
    intermediate = _CJK_SENTENCE_SPLIT_RE.sub("\n", cleaned)
    parts: List[str] = []
    for line in intermediate.splitlines():
        for piece in _SENTENCE_SPLIT_RE.split(line.strip()):
            piece = piece.strip()
            if piece:
                parts.append(piece)

    if len(parts) <= 1 or duration <= 0:
        return [{
            "text": cleaned,
            "start": 0.0,
            "end": round(max(0.0, duration), 3),
            "no_speech_prob": 0.0,
            "words": [],
        }]

    weights = [max(1, len(p)) for p in parts]
    total_weight = float(sum(weights))
    segments: List[Dict[str, Any]] = []
    cursor = 0.0

    for idx, (part, weight) in enumerate(zip(parts, weights)):
        seg_start = cursor
        if idx == len(parts) - 1:
            seg_end = duration
        else:
            seg_end = cursor + duration * (weight / total_weight)
        cursor = seg_end
        segments.append({
            "text": part,
            "start": round(seg_start, 3),
            "end": round(max(seg_start, seg_end), 3),
            "no_speech_prob": 0.0,
            "words": [],
        })

    return segments


class Qwen3AsrContainer(AbstractWhisperContainer):
    """
    Drop-in ASR container running Alibaba Qwen3-ASR (0.6B / 1.7B) on GPU (bf16/fp16) or CPU.
    Reuses whisper-webui's TEN-VAD / vocal isolation / MMS-FA alignment / diarization / LLM pipeline.
    """

    def __init__(
        self,
        model_name: str,
        device: str = None,
        compute_type: str = "float16",
        download_root: str = None,
        cache: ModelCache = None,
        models: List[ModelConfig] = [],
    ):
        super().__init__(model_name, device, compute_type, download_root, cache, models)

    def _get_model_config(self) -> Optional[ModelConfig]:
        for model in self.models:
            if model.name == self.model_name:
                return model
        return None

    def _resolve_model_id(self) -> str:
        cfg = self._get_model_config()
        url = cfg.url if cfg is not None else self.model_name
        if url in QWEN3_ASR_PRESETS:
            return QWEN3_ASR_PRESETS[url]
        return url

    def ensure_downloaded(self):
        model_id = self._resolve_model_id()
        return download_qwen3_model(model_id, cache_dir=self.download_root)

    def _create_model(self):
        from qwen_asr import Qwen3ASRModel

        local_model_dir = self.ensure_downloaded()

        use_cuda = (self.device != "cpu") and torch.cuda.is_available()
        if use_cuda:
            device_map = "cuda:0" if self.device in (None, "cuda", "auto") else self.device
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        else:
            device_map = "cpu"
            dtype = torch.float32

        print(f"Loading Qwen3-ASR model '{local_model_dir}' on {device_map} (dtype={dtype})")
        load_kwargs: Dict[str, Any] = {
            "dtype": dtype,
            "device_map": device_map,
            "max_inference_batch_size": 1,
            "max_new_tokens": 512,
        }

        return Qwen3ASRModel.from_pretrained(local_model_dir, **load_kwargs)

    def create_callback(
        self,
        language: str = None,
        task: str = None,
        prompt_strategy: AbstractPromptStrategy = None,
        **decodeOptions: dict,
    ) -> AbstractWhisperCallback:
        return Qwen3AsrCallback(
            self,
            language=language,
            task=task,
            prompt_strategy=prompt_strategy,
            **decodeOptions,
        )


class Qwen3AsrCallback(AbstractWhisperCallback):
    def __init__(
        self,
        model_container: Qwen3AsrContainer,
        language: str = None,
        task: str = None,
        prompt_strategy: AbstractPromptStrategy = None,
        **decodeOptions: dict,
    ):
        self.model_container = model_container
        self.language = language
        self.task = task
        self.prompt_strategy = prompt_strategy
        self.decodeOptions = decodeOptions

    def _to_samples(self, audio) -> np.ndarray:
        if isinstance(audio, str):
            from src.vad import load_audio
            return load_audio(audio, sample_rate=16000)
        if hasattr(audio, "detach"):
            arr = audio.detach().cpu().numpy()
        else:
            arr = np.asarray(audio)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def invoke(
        self,
        audio,
        segment_index: int,
        prompt: str,
        detected_language: str,
        progress_listener: ProgressListener = None,
    ):
        model = self.model_container.get_model()
        samples = self._to_samples(audio)
        sample_rate = 16000
        duration = len(samples) / float(sample_rate)

        if self.task == "translate":
            print("WARNING: Qwen3-ASR performs transcription in the spoken language (not speech translation). Use Whisper large-v3 for translation.")

        qwen_lang = normalize_qwen_language(self.language) if self.language else normalize_qwen_language(detected_language)

        # Combine initial prompt / sliding prompt window + hotwords into Qwen3-ASR's native `context`
        context_parts: List[str] = []
        hotwords = self.decodeOptions.get("hotwords")
        if hotwords and isinstance(hotwords, str) and hotwords.strip():
            context_parts.append(hotwords.strip())

        segment_prompt = (
            self.prompt_strategy.get_segment_prompt(segment_index, prompt, detected_language)
            if self.prompt_strategy
            else prompt
        )
        if segment_prompt and isinstance(segment_prompt, str) and segment_prompt.strip():
            context_parts.append(segment_prompt.strip())

        context = "\n".join(context_parts)

        results = model.transcribe(
            audio=(samples, sample_rate),
            context=context,
            language=qwen_lang,
            return_time_stamps=False,
        )

        item = results[0] if results else None
        raw_text = (getattr(item, "text", "") or "").strip() if item is not None else ""
        detected_qwen_lang = getattr(item, "language", "") if item is not None else ""
        lang_code = qwen_language_to_code(detected_qwen_lang) or qwen_language_to_code(qwen_lang)

        segments = split_text_to_timed_segments(raw_text, duration)

        verbose = self.decodeOptions.get("verbose", False)
        if verbose:
            for seg in segments:
                print(
                    "[{}->{}] {}".format(
                        format_timestamp(seg["start"], True),
                        format_timestamp(seg["end"], True),
                        seg["text"],
                    )
                )

        if progress_listener is not None:
            progress_listener.on_progress(duration, max(duration, 1e-6))
            progress_listener.on_finished()

        result = {
            "segments": segments,
            "text": raw_text,
            "language": lang_code,
            "language_probability": 1.0 if lang_code else None,
            "duration": duration,
        }

        if self.prompt_strategy:
            self.prompt_strategy.on_segment_finished(segment_index, prompt, detected_language, result)

        return result
