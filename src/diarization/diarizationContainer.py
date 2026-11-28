from typing import List, Optional

from src.diarization.diarization import (
    DEFAULT_DIARIZATION_BACKEND,
    Diarization,
    DiarizationEntry,
    resolve_diarization_backend,
)
from src.modelCache import GLOBAL_MODEL_CACHE, ModelCache
from src.vadParallel import ParallelContext


class DiarizationContainer:
    def __init__(
        self,
        auth_token: str = None,
        enable_daemon_process: bool = True,
        auto_cleanup_timeout_seconds=60,
        cache: ModelCache = None,
        backend: str = DEFAULT_DIARIZATION_BACKEND,
        model_dir: Optional[str] = None,
    ):
        self.auth_token = auth_token
        self.backend = resolve_diarization_backend(backend, auth_token=auth_token)
        self.model_dir = model_dir
        self.enable_daemon_process = enable_daemon_process
        self.auto_cleanup_timeout_seconds = auto_cleanup_timeout_seconds
        self.diarization_context: ParallelContext = None
        self.cache = cache
        self.model = None

    def run(self, audio_file, **kwargs):
        # Create parallel context if needed
        if self.diarization_context is None and self.enable_daemon_process:
            # Number of processes is set to 1 so GPU/CPU memory can be cleanly reclaimed on timeout
            self.diarization_context = ParallelContext(
                num_processes=1,
                auto_cleanup_timeout_seconds=self.auto_cleanup_timeout_seconds,
            )
            print("Created diarization context with auto cleanup timeout of %d seconds" % self.auto_cleanup_timeout_seconds)

        if self.diarization_context is None:
            return self.execute(audio_file, **kwargs)

        pool = self.diarization_context.get_pool()
        try:
            result = pool.apply(self.execute, (audio_file,), kwargs)
            return result
        finally:
            self.diarization_context.return_pool(pool)

    def mark_speakers(self, diarization_result: List[DiarizationEntry], whisper_result: dict):
        if self.model is not None:
            return self.model.mark_speakers(diarization_result, whisper_result)

        # Calling mark_speakers does not load heavy ML weights; use sherpa-onnx to avoid token requirement
        model = Diarization(auth_token=self.auth_token, backend="sherpa-onnx", model_dir=self.model_dir)
        return model.mark_speakers(diarization_result, whisper_result)

    def get_model(self):
        if self.model is None:
            cache_key = f"diarization:{self.backend}"
            factory = lambda: Diarization(auth_token=self.auth_token, backend=self.backend, model_dir=self.model_dir)
            if self.cache:
                print(f"Loading diarization model ({self.backend}) from cache")
                self.model = self.cache.get(cache_key, factory)
            else:
                print(f"Loading diarization model ({self.backend})")
                self.model = factory()
        return self.model

    def execute(self, audio_file, **kwargs):
        model = self.get_model()
        return list(model.run(audio_file, **kwargs))

    def cleanup(self):
        if self.diarization_context is not None:
            self.diarization_context.close()

    def __getstate__(self):
        return {
            "auth_token": self.auth_token,
            "backend": self.backend,
            "model_dir": self.model_dir,
            "enable_daemon_process": self.enable_daemon_process,
            "auto_cleanup_timeout_seconds": self.auto_cleanup_timeout_seconds,
        }

    def __setstate__(self, state):
        self.auth_token = state["auth_token"]
        self.backend = resolve_diarization_backend(
            state.get("backend", DEFAULT_DIARIZATION_BACKEND),
            auth_token=self.auth_token,
        )
        self.model_dir = state.get("model_dir")
        self.enable_daemon_process = state["enable_daemon_process"]
        self.auto_cleanup_timeout_seconds = state["auto_cleanup_timeout_seconds"]
        self.diarization_context = None
        self.cache = GLOBAL_MODEL_CACHE
        self.model = None
