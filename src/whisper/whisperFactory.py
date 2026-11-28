from typing import List
from src import modelCache
from src.config import ModelConfig
from src.whisper.abstractWhisperContainer import AbstractWhisperContainer

def create_whisper_container(whisper_implementation: str, 
                             model_name: str, device: str = None, compute_type: str = "float16",
                             download_root: str = None,
                             cache: modelCache = None, models: List[ModelConfig] = []) -> AbstractWhisperContainer:
    # Auto-route Parakeet / Qwen3-ASR models regardless of the global whisper_implementation setting
    matched_model = next((m for m in (models or []) if m.name == model_name), None)
    matched_type = (matched_model.type or "").lower() if matched_model is not None else ""

    if matched_type == "parakeet" or whisper_implementation in ("parakeet", "sherpa-parakeet"):
        print("Creating Parakeet-TDT container for " + str(model_name))
        from src.whisper.parakeetContainer import ParakeetContainer
        return ParakeetContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)

    if matched_type in ("qwen3-asr", "qwen3_asr") or whisper_implementation in ("qwen3-asr", "qwen3_asr"):
        print("Creating Qwen3-ASR container for " + str(model_name))
        from src.whisper.qwen3AsrContainer import Qwen3AsrContainer
        return Qwen3AsrContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)

    if matched_type in ("sensevoice", "sense-voice", "sense_voice") or whisper_implementation in ("sensevoice", "sense-voice"):
        print("Creating SenseVoice container for " + str(model_name))
        from src.whisper.senseVoiceContainer import SenseVoiceContainer
        return SenseVoiceContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)

    # CTranslate2-only HuggingFace repos (e.g. kotoba-whisper, anime-whisper) must always route to FasterWhisperContainer
    if matched_type in ("faster-whisper", "faster_whisper") and matched_model is not None and "/" in (matched_model.url or ""):
        print("Creating Faster-Whisper container for CTranslate2 model " + str(model_name))
        from src.whisper.fasterWhisperContainer import FasterWhisperContainer
        return FasterWhisperContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)

    print("Creating whisper container for " + whisper_implementation)

    if (whisper_implementation == "whisper"):
        from src.whisper.whisperContainer import WhisperContainer
        return WhisperContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)
    elif (whisper_implementation == "faster-whisper" or whisper_implementation == "faster_whisper"):
        # On AMD ROCm GPUs, CTranslate2 lacks ROCm support; automatically use PyTorch Whisper on GPU when installed
        if device != "cpu":
            try:
                import torch
                import ctranslate2
                if torch.cuda.is_available() and getattr(torch.version, "hip", None) and int(ctranslate2.get_cuda_device_count()) == 0:
                    import whisper  # noqa: F401
                    print(
                        "[WhisperFactory] Detected AMD ROCm GPU (CTranslate2 has no ROCm backend). "
                        "Auto-routing to PyTorch openai-whisper on ROCm GPU for full GPU acceleration."
                    )
                    from src.whisper.whisperContainer import WhisperContainer
                    return WhisperContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)
            except Exception:
                pass
        from src.whisper.fasterWhisperContainer import FasterWhisperContainer
        return FasterWhisperContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)
    elif (whisper_implementation == "dummy-whisper" or whisper_implementation == "dummy_whisper" or whisper_implementation == "dummy"):
        # This is useful for testing
        from src.whisper.dummyWhisperContainer import DummyWhisperContainer
        return DummyWhisperContainer(model_name=model_name, device=device, compute_type=compute_type, download_root=download_root, cache=cache, models=models)
    else:
        raise ValueError("Unknown Whisper implementation: " + whisper_implementation)