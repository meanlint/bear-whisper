import contextlib
import logging
import multiprocessing
import os
import shutil
import tempfile
from typing import Dict, Optional, Tuple

VOCAL_ISOLATION_VALUES = [
    "none",
    "mel-band-roformer",
    "bs-roformer",
    "mel-band-roformer-denoise",
]

# Maps user-facing preset name -> (audio-separator model filename, target stem name)
VOCAL_ISOLATION_MODELS: Dict[str, Tuple[str, str]] = {
    "mel-band-roformer": ("model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt", "Vocals"),
    "bs-roformer": ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "Vocals"),
    "mel-band-roformer-denoise": ("denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", "dry"),
}

DEFAULT_MODEL_CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".cache", "whisper-webui", "audio-separator-models"
)


def has_vocal_isolation_libraries() -> bool:
    try:
        import audio_separator  # noqa: F401
        return True
    except ImportError:
        return False


def _run_separation_worker(
    audio_path: str,
    mode: str,
    output_dir: str,
    model_file_dir: str,
    result_queue: multiprocessing.Queue,
):
    """
    Runs audio-separator in an isolated spawned subprocess so that 100% of its CUDA
    VRAM (allocator + context) is reclaimed by the OS before Whisper loads.
    """
    try:
        from audio_separator.separator import Separator

        model_filename, target_stem = VOCAL_ISOLATION_MODELS[mode]
        os.makedirs(model_file_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        separator = Separator(
            log_level=logging.INFO,
            model_file_dir=model_file_dir,
            output_dir=output_dir,
            output_format="WAV",
            output_single_stem=target_stem,
            use_autocast=True,
        )
        separator.load_model(model_filename=model_filename)
        output_files = separator.separate(audio_path)

        if not output_files:
            raise RuntimeError(f"Vocal isolation ({mode}) produced no output files.")

        resolved = [
            f if os.path.isabs(f) else os.path.join(output_dir, f)
            for f in output_files
        ]

        # Pick the matching target stem file if multiple files were returned
        selected = None
        stem_lower = target_stem.lower()
        for path in resolved:
            if stem_lower in os.path.basename(path).lower() and os.path.exists(path):
                selected = path
                break
        if selected is None:
            for path in resolved:
                if os.path.exists(path):
                    selected = path
                    break
        if selected is None:
            raise RuntimeError(f"Vocal isolation output files not found on disk: {resolved}")

        result_queue.put(("ok", selected))
    except Exception as exc:
        result_queue.put(("err", repr(exc)))


def isolate_vocals(
    audio_path: str,
    mode: str,
    output_dir: str,
    model_file_dir: Optional[str] = None,
) -> str:
    """
    Isolate vocals / denoise `audio_path` using the specified RoFormer preset.
    Returns the path to the processed WAV file inside `output_dir`.
    """
    if mode not in VOCAL_ISOLATION_MODELS:
        raise ValueError(
            f"Unsupported vocal_isolation mode '{mode}'. Expected one of: {', '.join(VOCAL_ISOLATION_VALUES)}"
        )

    if not has_vocal_isolation_libraries():
        raise RuntimeError(
            "audio-separator is not installed. Run `uv sync` to install vocal isolation dependencies."
        )

    cache_dir = model_file_dir or DEFAULT_MODEL_CACHE_DIR
    print(f"[Vocal Isolation] Running '{mode}' on {audio_path} (model cache: {cache_dir})")

    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    proc = ctx.Process(
        target=_run_separation_worker,
        args=(audio_path, mode, output_dir, cache_dir, result_queue),
    )
    proc.start()
    proc.join()

    if proc.exitcode != 0 and result_queue.empty():
        raise RuntimeError(f"Vocal isolation subprocess exited with code {proc.exitcode}")

    status, payload = result_queue.get()
    if status != "ok":
        raise RuntimeError(f"Vocal isolation failed ({mode}): {payload}")

    print(f"[Vocal Isolation] Output ready: {payload}")
    return payload


@contextlib.contextmanager
def isolated_audio_context(
    audio_path: str,
    mode: Optional[str],
    model_file_dir: Optional[str] = None,
):
    """
    Context manager yielding either the original `audio_path` (when `mode` is 'none'/None)
    or a temporary isolated vocals WAV file, cleaning up the temporary directory afterwards.
    """
    normalized = (mode or "none").strip().lower()
    if normalized == "none" or normalized == "":
        yield audio_path
        return

    temp_dir = tempfile.mkdtemp(prefix="whisper_webui_vocals_")
    try:
        isolated_path = isolate_vocals(
            audio_path=audio_path,
            mode=normalized,
            output_dir=temp_dir,
            model_file_dir=model_file_dir,
        )
        yield isolated_path
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
