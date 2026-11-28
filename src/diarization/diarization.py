import argparse
import json
import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import ffmpeg
import torch

DIARIZATION_BACKENDS = ["auto", "sherpa-onnx", "pyannote-3.1"]
DEFAULT_DIARIZATION_BACKEND = "auto"


def get_huggingface_token(auth_token: Optional[str] = None) -> Optional[str]:
    """Return configured HuggingFace token from explicit arg, env vars, or huggingface_hub cache."""
    for candidate in (
        auth_token,
        os.environ.get("HK_ACCESS_TOKEN"),
        os.environ.get("HF_TOKEN"),
        os.environ.get("HUGGINGFACE_HUB_TOKEN"),
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    try:
        from huggingface_hub import get_token

        token = get_token()
        if token and str(token).strip():
            return str(token).strip()
    except Exception:
        pass
    return None


def resolve_diarization_backend(
    backend: Optional[str],
    auth_token: Optional[str] = None,
    check_pyannote_lib: bool = True,
) -> str:
    """
    Resolve requested diarization backend into a concrete backend ('pyannote-3.1' or 'sherpa-onnx').
    When backend is 'auto' (or empty/None):
      - Selects 'pyannote-3.1' if a HuggingFace token is available (and pyannote.audio is installed).
      - Otherwise selects 'sherpa-onnx'.
    """
    requested = (backend or DEFAULT_DIARIZATION_BACKEND).strip().lower()
    if requested not in DIARIZATION_BACKENDS:
        raise ValueError(
            f"Unsupported diarization backend '{requested}'. Expected one of: {', '.join(DIARIZATION_BACKENDS)}"
        )
    if requested != "auto":
        return requested

    if get_huggingface_token(auth_token):
        if not check_pyannote_lib or Diarization.has_libraries("pyannote-3.1"):
            return "pyannote-3.1"
    return "sherpa-onnx"

DEFAULT_DIARIZATION_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "diarization",
)

SHERPA_SEG_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
SHERPA_SEG_DIRNAME = "sherpa-onnx-pyannote-segmentation-3-0"
SHERPA_EMB_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
SHERPA_EMB_FILENAME = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

PYANNOTE_MODEL_ID = "pyannote/speaker-diarization-3.1"


def ensure_sherpa_diarization_models(model_dir: Optional[str] = None):
    """
    Ensure the offline sherpa-onnx speaker diarization models (Pyannote 3.0 ONNX segmentation
    + 3D-Speaker ERes2Net embedding) exist locally, downloading them on first use without
    requiring any HuggingFace token.
    """
    target_dir = model_dir or DEFAULT_DIARIZATION_MODEL_DIR
    os.makedirs(target_dir, exist_ok=True)

    seg_model_path = os.path.join(target_dir, SHERPA_SEG_DIRNAME, "model.onnx")
    if not os.path.isfile(seg_model_path):
        archive_path = os.path.join(target_dir, SHERPA_SEG_DIRNAME + ".tar.bz2")
        tmp_archive = archive_path + ".tmp"
        print(f"[Diarization/sherpa-onnx] Downloading segmentation model -> {seg_model_path}")
        try:
            urllib.request.urlretrieve(SHERPA_SEG_ARCHIVE_URL, tmp_archive)
            os.replace(tmp_archive, archive_path)
            with tarfile.open(archive_path, "r:bz2") as tar:
                tar.extractall(path=target_dir)
        finally:
            for p in (tmp_archive, archive_path):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    emb_model_path = os.path.join(target_dir, SHERPA_EMB_FILENAME)
    if not os.path.isfile(emb_model_path):
        tmp_emb = emb_model_path + ".tmp"
        print(f"[Diarization/sherpa-onnx] Downloading 3D-Speaker embedding model -> {emb_model_path}")
        try:
            urllib.request.urlretrieve(SHERPA_EMB_URL, tmp_emb)
            os.replace(tmp_emb, emb_model_path)
        except Exception:
            if os.path.exists(tmp_emb):
                try:
                    os.remove(tmp_emb)
                except OSError:
                    pass
            raise

    return seg_model_path, emb_model_path


class DiarizationEntry:
    def __init__(self, start, end, speaker):
        self.start = float(start)
        self.end = float(end)
        self.speaker = speaker

    def __repr__(self):
        return f"<DiarizationEntry start={self.start} end={self.end} speaker={self.speaker}>"

    def toJson(self):
        return {
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
        }


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _join_words_text(words: List[Dict]) -> str:
    """
    Reconstruct readable text from word entries, preserving leading spaces from Whisper
    while avoiding unwanted spaces between CJK characters.
    """
    parts = []
    for w in words:
        piece = w.get("word", "")
        if not piece:
            continue
        if not parts:
            parts.append(piece)
        else:
            prev = parts[-1]
            if piece[0].isspace() or prev[-1].isspace() or _is_cjk_char(piece[0]) or _is_cjk_char(prev[-1]):
                parts.append(piece)
            elif piece[0] in ".,!?;:)]}'\"，。！？；：、":
                parts.append(piece)
            else:
                parts.append(" " + piece)
    return "".join(parts).strip()


class Diarization:
    def __init__(self, auth_token=None, backend: str = DEFAULT_DIARIZATION_BACKEND, model_dir: Optional[str] = None):
        requested = (backend or DEFAULT_DIARIZATION_BACKEND).strip().lower()
        if requested not in DIARIZATION_BACKENDS:
            raise ValueError(
                f"Unsupported diarization backend '{requested}'. Expected one of: {', '.join(DIARIZATION_BACKENDS)}"
            )

        self.requested_backend = requested
        self.model_dir = model_dir
        self.backend = resolve_diarization_backend(requested, auth_token=auth_token)
        self.auth_token = get_huggingface_token(auth_token) if self.backend == "pyannote-3.1" else auth_token
        self.initialized = False
        self.pipeline = None

        if self.requested_backend == "auto":
            reason = "HuggingFace token detected" if self.backend == "pyannote-3.1" else "no HuggingFace token detected"
            print(f"[Diarization] Auto-selected backend: {self.backend} ({reason})")

        # Only pyannote-3.1 requires a HuggingFace token
        if self.backend == "pyannote-3.1" and self.auth_token is None:
            raise ValueError(
                "No HuggingFace API Token provided for pyannote-3.1 - please set HF_TOKEN in .env / environment, "
                "set auth_token in config.json5, pass --auth_token, or switch diarization_backend to 'auto' or 'sherpa-onnx'."
            )

    @staticmethod
    def has_libraries(backend: Optional[str] = None) -> bool:
        try:
            import intervaltree  # noqa: F401
        except ImportError:
            return False

        has_sherpa = False
        try:
            import sherpa_onnx
            has_sherpa = hasattr(sherpa_onnx, "OfflineSpeakerDiarization")
        except ImportError:
            pass

        has_pyannote = False
        try:
            import pyannote.audio  # noqa: F401
            has_pyannote = True
        except (ImportError, AttributeError):
            pass

        if backend == "sherpa-onnx":
            return has_sherpa
        if backend == "pyannote-3.1":
            return has_pyannote
        return has_sherpa or has_pyannote

    def _initialize_pyannote(self):
        if self.initialized:
            return
        from pyannote.audio import Pipeline

        self.pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL_ID, use_auth_token=self.auth_token)
        if self.pipeline is None:
            raise RuntimeError(
                f"Failed to load {PYANNOTE_MODEL_ID}. Ensure your HuggingFace token has accepted the model terms."
            )
        self.initialized = True

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            print(f"Diarization ({PYANNOTE_MODEL_ID}) - using GPU")
            self.pipeline = self.pipeline.to(torch.device(0))
        else:
            print(f"Diarization ({PYANNOTE_MODEL_ID}) - using CPU")

    def _run_sherpa(self, audio_file: str, **kwargs):
        import sherpa_onnx
        from src.vad import load_audio

        seg_model, emb_model = ensure_sherpa_diarization_models(self.model_dir)
        num_speakers = kwargs.get("num_speakers")
        num_clusters = int(num_speakers) if num_speakers is not None and int(num_speakers) > 0 else -1
        threshold = float(kwargs.get("cluster_threshold", 0.5))

        num_threads = min(6, os.cpu_count() or 2)
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=seg_model,
                ),
                num_threads=num_threads,
                provider="cpu",
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=emb_model,
                num_threads=num_threads,
                provider="cpu",
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_clusters,
                threshold=threshold,
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        sd = sherpa_onnx.OfflineSpeakerDiarization(config)
        print(f"Diarization (sherpa-onnx, 3D-Speaker) - running on CPU (num_clusters={num_clusters})")

        samples = load_audio(audio_file, sample_rate=sd.sample_rate)
        result = sd.process(samples)
        for seg in result.sort_by_start_time():
            yield DiarizationEntry(seg.start, seg.end, f"SPEAKER_{int(seg.speaker):02d}")

    def _run_pyannote(self, audio_file: str, **kwargs):
        self._initialize_pyannote()
        audio_file_obj = Path(audio_file)

        if audio_file_obj.suffix.lower() in [".wav", ".flac", ".ogg", ".mat"]:
            target_file = audio_file
        else:
            fd, target_file = tempfile.mkstemp(prefix="diarization_", suffix=".wav")
            os.close(fd)
            try:
                ffmpeg.input(audio_file).output(target_file, ac=1, ar=16000).overwrite_output().run(
                    capture_stdout=True, capture_stderr=True
                )
            except ffmpeg.Error as e:
                if os.path.exists(target_file):
                    os.remove(target_file)
                raise RuntimeError(f"Error occurred during audio conversion: {e.stderr.decode(errors='replace')}")

        try:
            pyannote_kwargs = {}
            num_speakers = kwargs.get("num_speakers")
            min_speakers = kwargs.get("min_speakers")
            max_speakers = kwargs.get("max_speakers")
            if num_speakers is not None and int(num_speakers) > 0:
                pyannote_kwargs["num_speakers"] = int(num_speakers)
            else:
                if min_speakers is not None and int(min_speakers) > 0:
                    pyannote_kwargs["min_speakers"] = int(min_speakers)
                if max_speakers is not None and int(max_speakers) > 0:
                    pyannote_kwargs["max_speakers"] = int(max_speakers)

            diarization = self.pipeline(target_file, **pyannote_kwargs)
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                yield DiarizationEntry(turn.start, turn.end, speaker)
        finally:
            if target_file != audio_file and os.path.exists(target_file):
                os.remove(target_file)

    def run(self, audio_file, **kwargs):
        if self.backend == "sherpa-onnx":
            yield from self._run_sherpa(audio_file, **kwargs)
        else:
            yield from self._run_pyannote(audio_file, **kwargs)

    def _lookup_speaker(self, tree, entries: List[DiarizationEntry], start: float, end: float, max_nearest_gap: float = 0.5):
        """
        Return `(best_speaker, overlapping_intervals)` for `[start, end]`, falling back to
        the nearest diarization turn within `max_nearest_gap` seconds if there is no direct overlap.
        """
        overlapping = list(tree[start:end]) if end > start else list(tree.at(start))
        if overlapping:
            speaker_totals: Dict[str, float] = {}
            for interval in overlapping:
                overlap_start = max(interval.begin, start)
                overlap_end = min(interval.end, end)
                dur = max(0.0, overlap_end - overlap_start)
                spk = interval.data.speaker
                speaker_totals[spk] = speaker_totals.get(spk, 0.0) + dur
            best_speaker = max(speaker_totals.items(), key=lambda kv: kv[1])[0]
            return best_speaker, overlapping

        # Nearest-neighbor fallback for tiny boundary words
        mid = (start + end) / 2.0
        nearest_spk = None
        nearest_dist = max_nearest_gap
        for entry in entries:
            if mid < entry.start:
                dist = entry.start - mid
            elif mid > entry.end:
                dist = mid - entry.end
            else:
                dist = 0.0
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_spk = entry.speaker
        return nearest_spk, []

    def mark_speakers(self, diarization_result: List[DiarizationEntry], whisper_result: dict):
        from intervaltree import IntervalTree

        result = whisper_result.copy()
        tree = IntervalTree()
        for entry in diarization_result:
            if entry.end > entry.start:
                tree[entry.start:entry.end] = entry

        new_segments = []

        for segment in result.get("segments", []):
            words = segment.get("words") or []
            has_timed_words = len(words) > 0 and all("start" in w and "end" in w for w in words)

            if has_timed_words:
                # Word-level speaker attribution + automatic mid-segment split on speaker turns
                word_speakers = []
                for w in words:
                    w_start = float(w["start"])
                    w_end = float(w["end"])
                    spk, _ = self._lookup_speaker(tree, diarization_result, w_start, w_end)
                    word_copy = dict(w)
                    if spk is not None:
                        word_copy["speaker"] = spk
                    word_speakers.append((word_copy, spk))

                # Fill any None speaker between known words by inheriting the previous/next known speaker
                last_known = None
                for i in range(len(word_speakers)):
                    if word_speakers[i][1] is not None:
                        last_known = word_speakers[i][1]
                    elif last_known is not None:
                        word_speakers[i][0]["speaker"] = last_known
                        word_speakers[i] = (word_speakers[i][0], last_known)
                next_known = None
                for i in range(len(word_speakers) - 1, -1, -1):
                    if word_speakers[i][1] is not None:
                        next_known = word_speakers[i][1]
                    elif next_known is not None:
                        word_speakers[i][0]["speaker"] = next_known
                        word_speakers[i] = (word_speakers[i][0], next_known)

                # Group consecutive words with the same speaker
                groups: List[tuple] = []
                for word_copy, spk in word_speakers:
                    if not groups or groups[-1][0] != spk:
                        groups.append((spk, [word_copy]))
                    else:
                        groups[-1][1].append(word_copy)

                if len(groups) == 1:
                    spk = groups[0][0]
                    seg_copy = dict(segment)
                    seg_copy["words"] = groups[0][1]
                    _, overlapping = self._lookup_speaker(tree, diarization_result, float(segment["start"]), float(segment["end"]))
                    if spk is not None:
                        seg_copy["longest_speaker"] = spk
                    if overlapping:
                        seg_copy["speakers"] = [iv.data.toJson() for iv in overlapping]
                    new_segments.append(seg_copy)
                else:
                    for spk, grp_words in groups:
                        g_start = float(grp_words[0]["start"])
                        g_end = float(grp_words[-1]["end"])
                        _, overlapping = self._lookup_speaker(tree, diarization_result, g_start, g_end)
                        sub_seg = dict(segment)
                        sub_seg["start"] = g_start
                        sub_seg["end"] = max(g_end, g_start)
                        sub_seg["text"] = _join_words_text(grp_words)
                        sub_seg["words"] = grp_words
                        if spk is not None:
                            sub_seg["longest_speaker"] = spk
                        sub_seg["speakers"] = [iv.data.toJson() for iv in overlapping]
                        new_segments.append(sub_seg)
                continue

            # Fallback: segment-level attribution when no word timestamps are present
            segment_start = float(segment["start"])
            segment_end = float(segment["end"])
            longest_speaker, overlapping_speakers = self._lookup_speaker(
                tree, diarization_result, segment_start, segment_end, max_nearest_gap=0.0
            )
            seg_copy = dict(segment)
            if overlapping_speakers:
                seg_copy["longest_speaker"] = longest_speaker
                seg_copy["speakers"] = [iv.data.toJson() for iv in overlapping_speakers]
            new_segments.append(seg_copy)

        result["segments"] = new_segments
        return result


def _write_file(input_file: str, output_path: str, output_extension: str, file_writer=lambda f: None):
    if input_file is None:
        raise ValueError("input_file is required")
    if file_writer is None:
        raise ValueError("file_writer is required")

    if output_path is None:
        effective_path = os.path.splitext(input_file)[0] + "_output" + output_extension
    else:
        effective_path = output_path

    with open(effective_path, "w+", encoding="utf-8") as f:
        file_writer(f)

    print(f"Output saved to {effective_path}")


def main():
    from src.utils import write_srt
    from src.diarization.transcriptLoader import load_transcript

    parser = argparse.ArgumentParser(description="Add speakers to an SRT or Whisper JSON file.")
    parser.add_argument("audio_file", type=str, help="Input audio file")
    parser.add_argument("whisper_file", type=str, help="Input Whisper JSON/SRT file")
    parser.add_argument("--backend", type=str, default=DEFAULT_DIARIZATION_BACKEND, choices=DIARIZATION_BACKENDS)
    parser.add_argument("--output_json_file", type=str, default=None, help="Output JSON file (optional)")
    parser.add_argument("--output_srt_file", type=str, default=None, help="Output SRT file (optional)")
    parser.add_argument("--auth_token", type=str, default=None, help="HuggingFace API Token (pyannote-3.1 only)")
    parser.add_argument("--max_line_width", type=int, default=40, help="Maximum line width for SRT file (default 40)")
    parser.add_argument("--num_speakers", type=int, default=None, help="Number of speakers")
    parser.add_argument("--min_speakers", type=int, default=None, help="Minimum number of speakers")
    parser.add_argument("--max_speakers", type=int, default=None, help="Maximum number of speakers")

    args = parser.parse_args()
    whisper_result = load_transcript(args.whisper_file)

    diarization = Diarization(auth_token=args.auth_token, backend=args.backend)
    diarization_result = list(
        diarization.run(
            args.audio_file,
            num_speakers=args.num_speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
        )
    )

    marked_whisper_result = diarization.mark_speakers(diarization_result, whisper_result)

    _write_file(
        args.whisper_file,
        args.output_json_file,
        ".json",
        lambda f: json.dump(marked_whisper_result, f, indent=4, ensure_ascii=False),
    )
    _write_file(
        args.whisper_file,
        args.output_srt_file,
        ".srt",
        lambda f: write_srt(marked_whisper_result["segments"], f, maxLineWidth=args.max_line_width),
    )


if __name__ == "__main__":
    main()
