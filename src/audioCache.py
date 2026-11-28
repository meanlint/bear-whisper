import os
import tempfile
from typing import Optional, Union

import ffmpeg
import numpy as np


def _parse_time_seconds(value: Optional[Union[str, float, int]]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("s"):
        text = text[:-1]
    return float(text)


class DecodedAudioCache:
    """
    Decodes an input audio/video file once into a temporary 16 kHz mono float32 PCM file
    and serves sample-accurate slices via memory-mapping.

    Benefits:
    - Eliminates repeated `ffmpeg -ss` subprocess calls per VAD chunk and Whisper segment.
    - Eliminates VBR MP3/AAC/MKV seek timestamp drift across segments.
    - Picklable across multiprocessing 'spawn' workers without duplicating audio in RAM.
    """

    def __init__(self, source_path: str, pcm_path: str, sample_rate: int, num_samples: int):
        self.source_path = source_path
        self.pcm_path = pcm_path
        self.sample_rate = sample_rate
        self.num_samples = num_samples
        self._mmap: Optional[np.memmap] = None

    @classmethod
    def from_file(cls, audio_path: str, sample_rate: int = 16000) -> "DecodedAudioCache":
        fd, pcm_path = tempfile.mkstemp(prefix="whisper_webui_pcm_", suffix=".f32")
        os.close(fd)
        try:
            (
                ffmpeg.input(audio_path, threads=0)
                .output(pcm_path, format="f32le", acodec="pcm_f32le", ac=1, ar=sample_rate)
                .overwrite_output()
                .run(cmd="ffmpeg", capture_stdout=True, capture_stderr=True)
            )
            byte_size = os.path.getsize(pcm_path)
            num_samples = byte_size // 4
            return cls(source_path=audio_path, pcm_path=pcm_path, sample_rate=sample_rate, num_samples=num_samples)
        except ffmpeg.Error as e:
            if os.path.exists(pcm_path):
                os.remove(pcm_path)
            raise RuntimeError(f"Failed to decode audio once: {e.stderr.decode(errors='replace')}")
        except Exception:
            if os.path.exists(pcm_path):
                os.remove(pcm_path)
            raise

    @property
    def duration(self) -> float:
        return self.num_samples / float(self.sample_rate)

    def _get_mmap(self) -> np.memmap:
        if self._mmap is None:
            if self.num_samples == 0:
                return np.zeros(0, dtype=np.float32)
            self._mmap = np.memmap(self.pcm_path, dtype=np.float32, mode="r", shape=(self.num_samples,))
        return self._mmap

    def slice(self, start_time: Optional[Union[str, float]] = None,
              duration: Optional[Union[str, float]] = None) -> np.ndarray:
        if self.num_samples == 0:
            return np.zeros(0, dtype=np.float32)

        start_sec = _parse_time_seconds(start_time) or 0.0
        start_idx = max(0, min(self.num_samples, int(round(start_sec * self.sample_rate))))

        if duration is None:
            end_idx = self.num_samples
        else:
            dur_sec = _parse_time_seconds(duration)
            end_idx = max(start_idx, min(self.num_samples, start_idx + int(round(dur_sec * self.sample_rate))))

        data = self._get_mmap()
        # Return a contiguous writable float32 array (required by torch/faster-whisper/sherpa-onnx)
        return np.array(data[start_idx:end_idx], dtype=np.float32, copy=True)

    def close(self):
        if self._mmap is not None:
            # Close underlying mmap handle cleanly
            del self._mmap
            self._mmap = None

    def cleanup(self):
        self.close()
        if self.pcm_path and os.path.exists(self.pcm_path):
            try:
                os.remove(self.pcm_path)
            except OSError:
                pass

    def __getstate__(self):
        # Never pickle an open memmap handle across spawn workers
        return {
            "source_path": self.source_path,
            "pcm_path": self.pcm_path,
            "sample_rate": self.sample_rate,
            "num_samples": self.num_samples,
        }

    def __setstate__(self, state):
        self.source_path = state["source_path"]
        self.pcm_path = state["pcm_path"]
        self.sample_rate = state["sample_rate"]
        self.num_samples = state["num_samples"]
        self._mmap = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False
