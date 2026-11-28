from enum import Enum
import urllib

import os
from typing import List
from urllib.parse import urlparse
import json5
import torch

from tqdm import tqdm

class ModelConfig:
    def __init__(self, name: str, url: str, path: str = None, type: str = "whisper"):
        """
        Initialize a model configuration.

        name: Name of the model
        url: URL to download the model from
        path: Path to the model file. If not set, the model will be downloaded from the URL.
        type: Type of model. Can be whisper or huggingface.
        """
        self.name = name
        self.url = url
        self.path = path
        self.type = type

VAD_INITIAL_PROMPT_MODE_VALUES=["prepend_all_segments", "prepend_first_segment", "json_prompt_mode"]

VAD_CHOICES = [
    "none",
    "ten-vad",
    "ten-vad-skip-gaps",
    "ten-vad-expand-into-gaps",
    "silero-vad",
    "silero-vad-skip-gaps",
    "silero-vad-expand-into-gaps",
    "periodic-vad",
]

class VadInitialPromptMode(Enum):
    PREPEND_ALL_SEGMENTS = 1
    PREPREND_FIRST_SEGMENT = 2
    JSON_PROMPT_MODE = 3

    @staticmethod
    def from_string(s: str):
        normalized = s.lower() if s is not None else None

        if normalized == "prepend_all_segments":
            return VadInitialPromptMode.PREPEND_ALL_SEGMENTS
        elif normalized == "prepend_first_segment":
            return VadInitialPromptMode.PREPREND_FIRST_SEGMENT
        elif normalized == "json_prompt_mode":
            return VadInitialPromptMode.JSON_PROMPT_MODE
        elif normalized is not None and normalized != "":
            raise ValueError(f"Invalid value for VadInitialPromptMode: {s}")
        else:
            return None

class ApplicationConfig:
    def __init__(self, models: List[ModelConfig] = [], input_audio_max_duration: int = 600, 
                 share: bool = False, 
                 server_name: str = None, server_port: int = 7860, server_root: str = "",
                 queue_concurrency_count: int = 1, delete_uploaded_files: bool = True,
                 openai_api: bool = None, api_key: str = None,
                 whisper_implementation: str = "whisper",
                 default_model_name: str = "medium", default_vad: str = "ten-vad", 
                 vocal_isolation: str = "none",
                 vad_parallel_devices: str = "", vad_cpu_cores: int = 1, vad_process_timeout: int = 1800, 
                 auto_parallel: bool = False, output_dir: str = None,
                 model_dir: str = None, device: str = None, 
                 verbose: bool = True, task: str = "transcribe", language: str = None,
                 vad_initial_prompt_mode: str = "prepend_first_segment ", 
                 vad_merge_window: float = 5, vad_max_merge_size: float = 30,
                 vad_padding: float = 1, vad_prompt_window: float = 3,
                 temperature: float = 0, best_of: int = 5, beam_size: int = 5,
                 patience: float = None, length_penalty: float = None,
                 suppress_tokens: str = "-1", initial_prompt: str = None,
                 hotwords: str = None,
                 condition_on_previous_text: bool = True, fp16: bool = True,
                 compute_type: str = "float16", 
                 temperature_increment_on_fallback: float = 0.2, compression_ratio_threshold: float = 2.4,
                 logprob_threshold: float = -1.0, no_speech_threshold: float = 0.6,
                 hallucination_silence_threshold: float = 2.0,
                 repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
                 # Word timestamp settings
                 word_timestamps: bool = False, prepend_punctuations: str = "\"\'“¿([{-",
                 append_punctuations: str = "\"\'.。,，!！?？:：”)]}、", 
                 highlight_words: bool = False,
                 alignment: str = "none",
                 # Diarization
                 auth_token: str = None, diarization: bool = False,
                 diarization_backend: str = "pyannote-3.1",
                 diarization_speakers: int = 2,
                 diarization_min_speakers: int = 1, diarization_max_speakers: int = 5,
                 diarization_process_timeout: int = 60,
                 include_speaker_in_subtitles: bool = False,
                 # LLM post-processing (custom OpenAI-compatible API)
                 llm_postprocess: bool = False,
                 llm_task: str = "proofread",
                 llm_target_language: str = "简体中文",
                 llm_api_base_url: str = "https://api.openai.com/v1",
                 llm_api_key: str = None,
                 llm_model: str = "gpt-4o-mini",
                 llm_prompt: str = None,
                 llm_timeout: float = 300.0,
                 llm_batch_size: int = 0):
        
        self.models = models
        
        # WebUI settings
        self.input_audio_max_duration = input_audio_max_duration
        self.share = share
        self.server_name = server_name
        self.server_port = server_port
        self.server_root = server_root
        self.queue_concurrency_count = queue_concurrency_count
        self.delete_uploaded_files = delete_uploaded_files
        self.openai_api = openai_api
        self.api_key = api_key

        self.whisper_implementation = whisper_implementation
        self.default_model_name = default_model_name
        self.default_vad = default_vad
        self.vocal_isolation = vocal_isolation
        self.vad_parallel_devices = vad_parallel_devices
        self.vad_cpu_cores = vad_cpu_cores
        self.vad_process_timeout = vad_process_timeout
        self.auto_parallel = auto_parallel
        self.output_dir = output_dir

        self.model_dir = model_dir
        self.device = device
        self.verbose = verbose
        self.task = task
        self.language = language
        self.vad_initial_prompt_mode = vad_initial_prompt_mode
        self.vad_merge_window = vad_merge_window
        self.vad_max_merge_size = vad_max_merge_size
        self.vad_padding = vad_padding
        self.vad_prompt_window = vad_prompt_window
        self.temperature = temperature
        self.best_of = best_of
        self.beam_size = beam_size
        self.patience = patience
        self.length_penalty = length_penalty
        self.suppress_tokens = suppress_tokens
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords
        self.condition_on_previous_text = condition_on_previous_text
        self.fp16 = fp16
        self.compute_type = compute_type
        self.temperature_increment_on_fallback = temperature_increment_on_fallback
        self.compression_ratio_threshold = compression_ratio_threshold
        self.logprob_threshold = logprob_threshold
        self.no_speech_threshold = no_speech_threshold
        self.hallucination_silence_threshold = hallucination_silence_threshold
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        
        # Word timestamp & alignment settings
        self.word_timestamps = word_timestamps
        self.prepend_punctuations = prepend_punctuations
        self.append_punctuations = append_punctuations
        self.highlight_words = highlight_words
        self.alignment = alignment
        
        # Diarization settings
        self.auth_token = auth_token
        self.diarization = diarization
        self.diarization_backend = diarization_backend
        self.diarization_speakers = diarization_speakers
        self.diarization_min_speakers = diarization_min_speakers
        self.diarization_max_speakers = diarization_max_speakers
        self.diarization_process_timeout = diarization_process_timeout
        self.include_speaker_in_subtitles = include_speaker_in_subtitles

        # LLM post-processing settings
        self.llm_postprocess = llm_postprocess
        self.llm_task = llm_task
        self.llm_target_language = llm_target_language
        self.llm_api_base_url = llm_api_base_url
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model
        self.llm_prompt = llm_prompt
        self.llm_timeout = llm_timeout
        self.llm_batch_size = llm_batch_size

    def get_model_names(self):
        return [ x.name for x in self.models ]

    def update(self, **new_values):
        result = ApplicationConfig(**self.__dict__)

        for key, value in new_values.items():
            setattr(result, key, value)
        return result

    @staticmethod
    def create_default(**kwargs):
        config_path = os.environ.get("WHISPER_WEBUI_CONFIG", "config.json5")
        app_config = ApplicationConfig.parse_file(config_path)

        # Overlay machine-specific auto-detected config.local.json5 if present
        local_config_path = os.environ.get("WHISPER_WEBUI_LOCAL_CONFIG")
        if local_config_path is None:
            local_config_path = os.path.join(os.path.dirname(os.path.abspath(config_path)), "config.local.json5")
        if local_config_path and os.path.isfile(local_config_path):
            import json5

            with open(local_config_path, "r", encoding="utf-8") as f:
                local_data = json5.load(f) or {}
            if isinstance(local_data, dict):
                local_data.pop("models", None)
                valid_local = {k: v for k, v in local_data.items() if hasattr(app_config, k)}
                if valid_local:
                    app_config = app_config.update(**valid_local)

        # Let .env / environment variables override config.json5 & config.local.json5 defaults for custom LLM settings
        env_overrides = {}
        for env_key, attr in (
            ("WHISPER_WEBUI_LLM_BASE_URL", "llm_api_base_url"),
            ("WHISPER_WEBUI_LLM_API_KEY", "llm_api_key"),
            ("WHISPER_WEBUI_LLM_MODEL", "llm_model"),
            ("WHISPER_WEBUI_LLM_TASK", "llm_task"),
            ("WHISPER_WEBUI_LLM_TARGET_LANGUAGE", "llm_target_language"),
        ):
            val = os.environ.get(env_key)
            if val is not None and val.strip() != "":
                env_overrides[attr] = val.strip()

        timeout_env = os.environ.get("WHISPER_WEBUI_LLM_TIMEOUT")
        if timeout_env is not None and timeout_env.strip() != "":
            try:
                env_overrides["llm_timeout"] = float(timeout_env.strip())
            except ValueError:
                pass

        batch_env = os.environ.get("WHISPER_WEBUI_LLM_BATCH_SIZE")
        if batch_env is not None and batch_env.strip() != "":
            try:
                env_overrides["llm_batch_size"] = max(0, int(batch_env.strip()))
            except ValueError:
                pass

        if env_overrides:
            app_config = app_config.update(**env_overrides)

        # Update with kwargs
        if len(kwargs) > 0:
            app_config = app_config.update(**kwargs)
        return app_config

    @staticmethod
    def parse_file(config_path: str):
        import json5

        with open(config_path, "r", encoding="utf-8") as f:
            # Load using json5
            data = json5.load(f)
            data_models = data.pop("models", [])

            models = [ ModelConfig(**x) for x in data_models ]

            return ApplicationConfig(models, **data)
