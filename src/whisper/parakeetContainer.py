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

DEFAULT_PARAKEET_MODEL_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "parakeet",
)

PARAKEET_PRESETS = {
    "parakeet-tdt-0.6b-v2": {
        "dirname": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
        "language": "en",
        "multilingual": False,
    },
    "parakeet-tdt-0.6b-v3": {
        "dirname": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        "language": None,
        "multilingual": True,
    },
}


def _find_onnx_file(directory: str, prefix: str) -> str:
    for candidate in (f"{prefix}.int8.onnx", f"{prefix}.onnx", f"{prefix}.fp16.onnx"):
        full = os.path.join(directory, candidate)
        if os.path.isfile(full):
            return full
    raise FileNotFoundError(f"Could not find {prefix}*.onnx in {directory}")


def ensure_parakeet_model(model_url: str, download_root: Optional[str] = None) -> str:
    """
    Ensure the requested sherpa-onnx Parakeet-TDT model directory is present locally,
    downloading and extracting the official k2-fsa archive on first use.
    """
    if model_url and os.path.isdir(model_url):
        return model_url

    root = download_root or DEFAULT_PARAKEET_MODEL_ROOT
    os.makedirs(root, exist_ok=True)

    preset = PARAKEET_PRESETS.get(model_url)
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
            f"Unknown Parakeet model '{model_url}'. Use 'parakeet-tdt-0.6b-v2', an archive URL, or a local directory."
        )

    tokens_path = os.path.join(expected_dir, "tokens.txt")
    if os.path.isfile(tokens_path):
        return expected_dir

    archive_path = os.path.join(root, os.path.basename(archive_url))
    tmp_archive = archive_path + ".tmp"
    print(f"[Parakeet-TDT] Downloading {archive_url} -> {expected_dir} ...")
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
        raise RuntimeError(f"Extracted Parakeet archive did not contain expected {tokens_path}")

    print(f"[Parakeet-TDT] Model ready at {expected_dir}")
    return expected_dir


def _tokens_to_words_and_segments(
    tokens: List[str],
    timestamps: List[float],
    durations: Optional[List[float]],
    audio_duration: float,
    full_text: str,
) -> List[Dict[str, Any]]:
    """
    Convert SentencePiece subword tokens + per-token timestamps from Parakeet-TDT
    into clean word-level timestamps and sentence/pause-delimited subtitle segments.
    """
    if not tokens or not timestamps:
        cleaned = (full_text or "").strip()
        if not cleaned:
            return []
        return [{
            "text": cleaned,
            "start": 0.0,
            "end": round(audio_duration, 3),
            "no_speech_prob": 0.0,
            "words": [],
        }]

    n = min(len(tokens), len(timestamps))
    words: List[Dict[str, Any]] = []

    for i in range(n):
        raw_tok = tokens[i]
        t_start = float(timestamps[i])
        if durations and i < len(durations) and durations[i] is not None and float(durations[i]) > 0:
            t_end = t_start + float(durations[i])
        elif i + 1 < n:
            t_end = max(t_start, float(timestamps[i + 1]))
        else:
            t_end = max(t_start, audio_duration)
        t_end = min(audio_duration, max(t_start, t_end))

        # SentencePiece uses '▁' (U+2581) or leading space to mark a new word boundary
        is_new_word = raw_tok.startswith("\u2581") or raw_tok.startswith(" ")
        piece = raw_tok.replace("\u2581", " ").strip()
        if not piece:
            continue

        if not words or is_new_word:
            words.append({
                "word": piece,
                "start": round(t_start, 3),
                "end": round(t_end, 3),
                "probability": 1.0,
            })
        else:
            words[-1]["word"] += piece
            words[-1]["end"] = round(max(words[-1]["end"], t_end), 3)

    if not words:
        cleaned = (full_text or "").strip()
        return [{
            "text": cleaned,
            "start": 0.0,
            "end": round(audio_duration, 3),
            "no_speech_prob": 0.0,
            "words": [],
        }] if cleaned else []

    # Group words into readable subtitle segments at sentence punctuation or pauses > 0.8s
    segments: List[Dict[str, Any]] = []
    cur_words: List[Dict[str, Any]] = []

    for idx, w in enumerate(words):
        if cur_words:
            gap = w["start"] - cur_words[-1]["end"]
            prev_word = cur_words[-1]["word"]
            ends_sentence = prev_word.endswith((".", "?", "!", "。", "？", "！"))
            cur_dur = cur_words[-1]["end"] - cur_words[0]["start"]
            if (ends_sentence and (len(cur_words) >= 3 or gap >= 0.2)) or gap >= 0.8 or cur_dur >= 12.0:
                segments.append({
                    "text": " ".join(x["word"] for x in cur_words),
                    "start": cur_words[0]["start"],
                    "end": cur_words[-1]["end"],
                    "no_speech_prob": 0.0,
                    "words": cur_words,
                })
                cur_words = []
        cur_words.append(w)

    if cur_words:
        segments.append({
            "text": " ".join(x["word"] for x in cur_words),
            "start": cur_words[0]["start"],
            "end": cur_words[-1]["end"],
            "no_speech_prob": 0.0,
            "words": cur_words,
        })

    return segments


class ParakeetContainer(AbstractWhisperContainer):
    """
    Drop-in ASR container running NVIDIA Parakeet-TDT-0.6B-v2 via sherpa-onnx (NeMo Transducer).
    Reuses the entire whisper-webui TEN-VAD / vocal isolation / diarization / LLM pipeline.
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
        path = ensure_parakeet_model(model_url, download_root=self.download_root)
        if model_config is not None:
            model_config.path = path
        return path

    def _create_model(self):
        import sherpa_onnx

        model_dir = self.ensure_downloaded()
        encoder = _find_onnx_file(model_dir, "encoder")
        decoder = _find_onnx_file(model_dir, "decoder")
        joiner = _find_onnx_file(model_dir, "joiner")
        tokens = os.path.join(model_dir, "tokens.txt")

        num_threads = min(6, os.cpu_count() or 4)
        print(f"Loading NVIDIA Parakeet-TDT model '{self.model_name}' from {model_dir} (threads={num_threads})")
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            tokens=tokens,
            model_type="nemo_transducer",
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )

    def create_callback(
        self,
        language: str = None,
        task: str = None,
        prompt_strategy: AbstractPromptStrategy = None,
        **decodeOptions: dict,
    ) -> AbstractWhisperCallback:
        return ParakeetCallback(
            self,
            language=language,
            task=task,
            prompt_strategy=prompt_strategy,
            **decodeOptions,
        )


class ParakeetCallback(AbstractWhisperCallback):
    def __init__(
        self,
        model_container: ParakeetContainer,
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
        # Per k2-fsa/sherpa-onnx#4024: very quiet audio degrades Parakeet-TDT frontend; normalize gain safely
        if len(samples) > 0:
            peak = float(np.max(np.abs(samples)))
            if 1e-5 < peak < 0.25:
                samples = samples * (0.5 / peak)

        preset = PARAKEET_PRESETS.get(self.model_container.model_name, {})
        is_multilingual = bool(preset.get("multilingual", False))

        if self.task == "translate":
            print(f"WARNING: {self.model_container.model_name} performs transcription only (not translation). Use Whisper large-v3 or LLM post-processing for translation.")
        if (not is_multilingual) and self.language and self.language.strip().lower() not in ("en", "english"):
            print(f"WARNING: {self.model_container.model_name} is an English-only model (requested language='{self.language}'). Use parakeet-tdt-0.6b-v3, Qwen3-ASR, or Whisper large-v3 for non-English audio.")

        sample_rate = 16000
        duration = len(samples) / float(sample_rate)

        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(stream)

        res = stream.result
        raw_text = (getattr(res, "text", "") or "").strip()
        tokens = list(getattr(res, "tokens", []) or [])
        timestamps = list(getattr(res, "timestamps", []) or [])
        durations = list(getattr(res, "durations", []) or [])

        segments = _tokens_to_words_and_segments(tokens, timestamps, durations, duration, raw_text)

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

        text = " ".join(seg["text"] for seg in segments) if segments else raw_text
        lang_code = preset.get("language") or (self.language.strip().lower()[:2] if self.language else "en")

        result = {
            "segments": segments,
            "text": text,
            "language": lang_code,
            "language_probability": 1.0,
            "duration": duration,
        }

        if self.prompt_strategy:
            self.prompt_strategy.on_segment_finished(segment_index, prompt, detected_language, result)

        return result
