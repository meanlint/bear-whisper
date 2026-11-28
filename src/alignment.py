import multiprocessing
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ALIGNMENT_VALUES = ["none", "mms-fa"]

# Split text into word-level tokens: each CJK ideograph/kana/hangul character is its own token,
# while contiguous Latin/Cyrillic/Arabic/numeric runs stay together as words.
_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af][^\s\w\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]*"
    r"|[^\s\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+"
)


def has_alignment_libraries() -> bool:
    try:
        import torchaudio
        import uroman  # noqa: F401
        return hasattr(torchaudio.pipelines, "MMS_FA")
    except ImportError:
        return False


def tokenize_for_alignment(text: str) -> List[str]:
    """
    Split transcript text into display tokens suitable for multilingual forced alignment.
    """
    if not text:
        return []
    return [m.group(0) for m in _TOKEN_RE.finditer(text.strip()) if m.group(0).strip()]


def romanize_tokens_for_mms(
    tokens: List[str],
    valid_chars: set,
    romanizer=None,
) -> Tuple[List[str], List[int]]:
    """
    Convert display tokens into MMS_FA-compatible romanized tokens (`a-z`, `'`, or `*`).
    Returns `(mms_tokens, orig_indices)` mapping each alignable token back to `tokens`.
    """
    if romanizer is None:
        import uroman
        romanizer = uroman.Uroman()

    mms_tokens: List[str] = []
    orig_indices: List[int] = []

    for idx, tok in enumerate(tokens):
        rom = romanizer.romanize_string(tok).lower()
        cleaned = "".join(ch for ch in rom if ch in valid_chars and ch not in ("-", "*"))
        if cleaned:
            mms_tokens.append(cleaned)
            orig_indices.append(idx)
        elif any(ch.isalnum() for ch in tok):
            # Fallback wildcard for pure digits or untransliterable tokens
            mms_tokens.append("*")
            orig_indices.append(idx)

    return mms_tokens, orig_indices


def _align_worker(
    audio_path: str,
    segments: List[Dict[str, Any]],
    device: Optional[str],
    result_queue: multiprocessing.Queue,
):
    """
    Run Meta MMS_FA forced alignment in an isolated spawned subprocess so GPU VRAM
    is completely released back to the OS once alignment completes.
    """
    try:
        import torch
        import torchaudio
        import uroman
        from src.audioCache import DecodedAudioCache

        bundle = torchaudio.pipelines.MMS_FA
        sr = bundle.sample_rate
        valid_chars = set(bundle.get_dict().keys())

        if device is None:
            target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            target_device = torch.device(device)

        model = bundle.get_model().to(target_device)
        model.eval()
        tokenizer = bundle.get_tokenizer()
        aligner = bundle.get_aligner()
        romanizer = uroman.Uroman()

        aligned_segments: List[Dict[str, Any]] = []
        margin = 0.35

        with DecodedAudioCache.from_file(audio_path, sample_rate=sr) as cache:
            total_dur = cache.duration

            for seg in segments:
                new_seg = dict(seg)
                text = (seg.get("text") or "").strip()
                orig_start = float(seg.get("start", 0.0))
                orig_end = float(seg.get("end", orig_start))

                if not text or orig_end <= orig_start:
                    aligned_segments.append(new_seg)
                    continue

                tokens = tokenize_for_alignment(text)
                mms_tokens, orig_indices = romanize_tokens_for_mms(tokens, valid_chars, romanizer=romanizer)
                if not mms_tokens:
                    aligned_segments.append(new_seg)
                    continue

                win_start = max(0.0, orig_start - margin)
                win_end = min(total_dur, orig_end + margin)
                win_dur = win_end - win_start
                if win_dur < 0.08:
                    aligned_segments.append(new_seg)
                    continue

                wav_np = cache.slice(win_start, win_dur)
                if len(wav_np) < 400:
                    aligned_segments.append(new_seg)
                    continue

                try:
                    waveform = torch.from_numpy(wav_np).unsqueeze(0).to(target_device)
                    with torch.inference_mode():
                        if target_device.type == "cuda":
                            with torch.amp.autocast("cuda"):
                                emission, _ = model(waveform)
                        else:
                            emission, _ = model(waveform)

                    emission_cpu = emission[0].float().cpu()
                    num_frames = emission_cpu.shape[0]
                    token_ids = tokenizer(mms_tokens)
                    if sum(len(t) for t in token_ids) >= num_frames:
                        # Too few audio frames for forced alignment; keep original timing
                        aligned_segments.append(new_seg)
                        continue

                    token_spans = aligner(emission_cpu, token_ids)
                    ratio = win_dur / float(num_frames)

                    aligned_words = []
                    for spans, tok_idx in zip(token_spans, orig_indices):
                        if not spans:
                            continue
                        w_start = win_start + spans[0].start * ratio
                        w_end = win_start + spans[-1].end * ratio
                        score = float(sum(s.score for s in spans) / len(spans))
                        aligned_words.append({
                            "word": tokens[tok_idx],
                            "start": round(w_start, 3),
                            "end": round(max(w_end, w_start), 3),
                            "probability": round(score, 4),
                        })

                    if aligned_words:
                        new_seg["words"] = aligned_words
                        new_seg["start"] = aligned_words[0]["start"]
                        new_seg["end"] = max(aligned_words[-1]["end"], new_seg["start"])
                except Exception as exc:
                    print(f"[Alignment] Skipping segment [{orig_start:.2f}-{orig_end:.2f}]: {exc}")

                aligned_segments.append(new_seg)

        result_queue.put(("ok", aligned_segments))
    except Exception as exc:
        result_queue.put(("err", repr(exc)))


def align_result(
    audio_path: str,
    whisper_result: Dict[str, Any],
    mode: Optional[str] = "none",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Apply word-level forced alignment to `whisper_result` when `mode == 'mms-fa'`.
    Returns a copy of `whisper_result` with refined word and segment timestamps.
    """
    normalized = (mode or "none").strip().lower()
    if normalized in ("", "none"):
        return whisper_result
    if normalized != "mms-fa":
        raise ValueError(
            f"Unsupported alignment mode '{mode}'. Expected one of: {', '.join(ALIGNMENT_VALUES)}"
        )
    if not has_alignment_libraries():
        raise RuntimeError("Forced alignment requires torchaudio (with MMS_FA) and uroman.")

    segments = whisper_result.get("segments") or []
    if not segments or not audio_path or not os.path.isfile(audio_path):
        return whisper_result

    print(f"[Alignment] Running Meta MMS-FA forced alignment on {len(segments)} segments...")
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_align_worker, args=(audio_path, segments, device, q))
    proc.start()
    proc.join()

    if proc.exitcode != 0 and q.empty():
        raise RuntimeError(f"Forced alignment subprocess exited with code {proc.exitcode}")

    status, payload = q.get()
    if status != "ok":
        raise RuntimeError(f"Forced alignment failed: {payload}")

    updated = whisper_result.copy()
    updated["segments"] = payload
    print("[Alignment] Forced alignment complete.")
    return updated
