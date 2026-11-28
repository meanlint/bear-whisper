import os
import tarfile
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import ModelConfig
from src.hooks.progressListener import ProgressListener
from src.modelCache import ModelCache
from src.prompts.abstractPromptStrategy import AbstractPromptStrategy
from src.utils import format_timestamp
from src.whisper.abstractWhisperContainer import (
    AbstractWhisperCallback,
    AbstractWhisperContainer,
)
from src.whisper.qwen3AsrContainer import split_text_to_timed_segments

DEFAULT_SENSEVOICE_MODEL_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "sensevoice",
)

SENSEVOICE_PRESETS = {
    "sensevoice-small": {
        "dirname": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
    },
}

_SENSEVOICE_LANG_MAP = {
    "chinese": "zh",
    "zh": "zh",
    "cantonese": "yue",
    "yue": "yue",
    "english": "en",
    "en": "en",
    "japanese": "ja",
    "ja": "ja",
    "korean": "ko",
    "ko": "ko",
}


def normalize_sensevoice_language(language: Optional[str]) -> str:
    if not language:
        return ""
    return _SENSEVOICE_LANG_MAP.get(language.strip().lower(), "")


def _find_sensevoice_onnx(directory: str) -> str:
    for candidate in ("model.int8.onnx", "model.onnx"):
        full = os.path.join(directory, candidate)
        if os.path.isfile(full):
            return full
    raise FileNotFoundError(f"Could not find model*.onnx in {directory}")


def ensure_sensevoice_model(model_url: str, download_root: Optional[str] = None) -> str:
    """
    Ensure the sherpa-onnx SenseVoice-Small model directory exists locally,
    downloading and extracting the official k2-fsa archive on first use.
    """
    if model_url and os.path.isdir(model_url):
        return model_url

    root = download_root or DEFAULT_SENSEVOICE_MODEL_ROOT
    os.makedirs(root, exist_ok=True)

    preset = SENSEVOICE_PRESETS.get(model_url)
    if preset is not None:
        archive_url = preset["url"]
        expected_dir = os.path.join(root, preset["dirname"])
    elif model_url.startswith("http://") or model_url.startswith("https://"):
        archive_url = model_url
        basename = os.path.basename(model_url)
        dirname = basename.replace(".tar.bz2", "").replace(".tar.gz", "")
        expected_dir = os.path.join(root, dirname)
    else:
        raise ValueError(
            f"Unknown SenseVoice model '{model_url}'. Use 'sensevoice-small', an archive URL, or a local directory."
        )

    tokens_path = os.path.join(expected_dir, "tokens.txt")
    if os.path.isfile(tokens_path):
        return expected_dir

    archive_path = os.path.join(root, os.path.basename(archive_url))
    tmp_archive = archive_path + ".tmp"
    print(f"[SenseVoice] Downloading {archive_url} -> {expected_dir} ...")
    try:
        urllib.request.urlretrieve(archive_url, tmp_archive)
        os.replace(tmp_archive, archive_path)
        mode = "r:bz2" if archive_path.endswith(".bz2") else "r:*"
        with tarfile.open(archive_path, mode) as tar:
            tar.extractall(path=root)
    finally:
        for p in (tmp_archive, archive_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    if not os.path.isfile(tokens_path):
        raise RuntimeError(f"Extracted SenseVoice archive did not contain expected {tokens_path}")

    print(f"[SenseVoice] Model ready at {expected_dir}")
    return expected_dir


class SenseVoiceContainer(AbstractWhisperContainer):
    """
    Drop-in ASR container running Alibaba SenseVoice-Small via sherpa-onnx (ONNX CPU, ~10-15x realtime).
    Supports Chinese, Cantonese, English, Japanese, and Korean with built-in punctuation & ITN.
    """

    def __init__(
        self,
        model_name: str,
        device: str = None,
        compute_type: str = "int8",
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

    def ensure_downloaded(self):
        model_config = self._get_model_config()
        model_url = model_config.url if model_config is not None else self.model_name
        path = ensure_sensevoice_model(model_url, download_root=self.download_root)
        if model_config is not None:
            model_config.path = path
        return path

    def _create_model(self):
        import sherpa_onnx

        model_dir = self.ensure_downloaded()
        model_onnx = _find_sensevoice_onnx(model_dir)
        tokens = os.path.join(model_dir, "tokens.txt")

        num_threads = min(6, os.cpu_count() or 4)
        print(f"Loading SenseVoice model '{self.model_name}' from {model_dir} (threads={num_threads})")
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model_onnx,
            tokens=tokens,
            num_threads=num_threads,
            use_itn=True,
            provider="cpu",
        )

    def create_callback(
        self,
        language: str = None,
        task: str = None,
        prompt_strategy: AbstractPromptStrategy = None,
        **decodeOptions: dict,
    ) -> AbstractWhisperCallback:
        return SenseVoiceCallback(
            self,
            language=language,
            task=task,
            prompt_strategy=prompt_strategy,
            **decodeOptions,
        )


class SenseVoiceCallback(AbstractWhisperCallback):
    def __init__(
        self,
        model_container: SenseVoiceContainer,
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
        recognizer = self.model_container.get_model()
        samples = self._to_samples(audio)
        sample_rate = 16000
        duration = len(samples) / float(sample_rate)

        if self.task == "translate":
            print("WARNING: sensevoice-small performs transcription only (not translation). Use Whisper large-v3 or LLM post-processing for translation.")

        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(stream)

        res = stream.result
        raw_text = (getattr(res, "text", "") or "").strip()
        raw_lang = (getattr(res, "lang", "") or "").strip().strip("<|>")
        lang_code = raw_lang or normalize_sensevoice_language(self.language) or normalize_sensevoice_language(detected_language) or "zh"
        if lang_code == "yue":
            lang_code = "zh"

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
            "language_probability": 1.0,
            "duration": duration,
        }

        if self.prompt_strategy:
            self.prompt_strategy.on_segment_finished(segment_index, prompt, detected_language, result)

        return result
