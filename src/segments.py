from typing import Any, Callable, Dict, List, Optional
import copy
import math

import numpy as np


def merge_timestamps(timestamps: List[Dict[str, Any]], merge_window: float = 5, max_merge_size: float = 30, padding_left: float = 1, padding_right: float = 1):
    result = []

    if len(timestamps) == 0:
        return result
    if max_merge_size is None:
        return timestamps

    if padding_left is None:
        padding_left = 0
    if padding_right is None:
        padding_right = 0

    processed_time = 0
    current_segment = None

    for i in range(len(timestamps)):
        next_segment = timestamps[i]

        delta = next_segment['start'] - processed_time

        # Note that segments can still be longer than the max merge size, they just won't be merged in that case
        if current_segment is None or (merge_window is not None and delta > merge_window) \
                 or next_segment['end'] - current_segment['start'] > max_merge_size:
            # Finish the current segment
            if current_segment is not None:
                # Add right padding
                finish_padding = min(padding_right, delta / 2) if delta < padding_left + padding_right else padding_right
                current_segment['end'] += finish_padding
                delta -= finish_padding

                result.append(current_segment)

            # Start a new segment
            current_segment = copy.deepcopy(next_segment)

            # Pad the segment
            current_segment['start'] = current_segment['start'] - min(padding_left, delta)
            processed_time = current_segment['end']

        else:
            # Merge the segment
            current_segment['end'] = next_segment['end']
            processed_time = current_segment['end']
        
    # Add the last segment
    if current_segment is not None:
        current_segment['end'] += padding_right
        result.append(current_segment)
    
    return result


def _find_lowest_energy_split(
    audio_slice: np.ndarray,
    slice_start_sec: float,
    sample_rate: int,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
) -> float:
    """
    Find the timestamp (in seconds) within `audio_slice` that has the lowest short-time
    RMS energy (typically a breath or micro-pause between words).
    """
    n = len(audio_slice)
    if n == 0:
        return slice_start_sec

    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sample_rate * hop_ms / 1000.0)))

    if n <= frame_len:
        return slice_start_sec + (n / 2.0) / sample_rate

    # Vectorized frame energy via cumulative sum of squares
    sq = np.square(audio_slice.astype(np.float64, copy=False))
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, n - frame_len + 1, hop_len)
    energies = (csum[starts + frame_len] - csum[starts]) / frame_len

    best_idx = int(np.argmin(energies))
    center_sample = starts[best_idx] + frame_len / 2.0
    return slice_start_sec + center_sample / float(sample_rate)


def split_long_segments(
    segments: List[Dict[str, Any]],
    max_segment_size: Optional[float],
    audio_slicer: Optional[Callable[[float, float], np.ndarray]] = None,
    sample_rate: int = 16000,
    search_window: float = 4.0,
) -> List[Dict[str, Any]]:
    """
    Split any segment longer than `max_segment_size` (e.g. >30s continuous speech) so Whisper
    stays within its native 30-second receptive field and avoids sliding-window hallucinations.

    When `audio_slicer(start_sec, duration_sec)` is provided, cuts are placed at the lowest-RMS
    energy valley inside `[target - search_window, target]` rather than mid-word.
    """
    if not segments or max_segment_size is None or max_segment_size <= 0:
        return segments

    result: List[Dict[str, Any]] = []

    for seg in segments:
        start = float(seg["start"])
        end = float(seg["end"])
        duration = end - start

        # Allow a tiny tolerance (padding) only if strictly within max_segment_size
        if duration <= max_segment_size:
            result.append(seg)
            continue

        cur_start = start
        while end - cur_start > max_segment_size:
            remaining = end - cur_start
            # Balance the split if remaining is only slightly above max_segment_size
            num_chunks = int(math.ceil(remaining / max_segment_size))
            ideal_chunk = min(max_segment_size, remaining / num_chunks)
            target_cut = cur_start + ideal_chunk

            cut_time = target_cut
            if audio_slicer is not None:
                half_win = min(search_window / 2.0, ideal_chunk * 0.25)
                win_start = max(cur_start + 1.0, target_cut - half_win)
                win_end = min(cur_start + max_segment_size, end - 1.0, target_cut + half_win)
                if win_end > win_start + 0.05:
                    try:
                        audio_slice = audio_slicer(win_start, win_end - win_start)
                        if audio_slice is not None and len(audio_slice) > 0:
                            cut_time = _find_lowest_energy_split(audio_slice, win_start, sample_rate)
                    except Exception:
                        cut_time = target_cut

            # Safety clamp to guarantee forward progress
            cut_time = max(cur_start + 1.0, min(cur_start + max_segment_size, end - 0.5, cut_time))

            piece = copy.deepcopy(seg)
            piece["start"] = cur_start
            piece["end"] = cut_time
            result.append(piece)
            cur_start = cut_time

        if end - cur_start > 0:
            tail = copy.deepcopy(seg)
            tail["start"] = cur_start
            tail["end"] = end
            result.append(tail)

    return result
