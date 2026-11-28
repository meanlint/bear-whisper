from datetime import datetime
import json
import math
import time
from typing import Callable, Iterator, Union
import argparse

from io import StringIO
import os
import pathlib
import tempfile
import zipfile
import numpy as np

import torch

from src.alignment import ALIGNMENT_VALUES, align_result, has_alignment_libraries
from src.config import VAD_CHOICES, VAD_INITIAL_PROMPT_MODE_VALUES, ApplicationConfig, VadInitialPromptMode
from src.diarization.diarization import (
    DEFAULT_DIARIZATION_BACKEND,
    DIARIZATION_BACKENDS,
    Diarization,
    resolve_diarization_backend,
)
from src.diarization.diarizationContainer import DiarizationContainer
from src.diarization.transcriptLoader import load_transcript
from src.hooks.progressListener import ProgressListener
from src.hooks.subTaskProgressListener import SubTaskProgressListener
from src.languages import get_language_names
from src.llmPostProcess import LLM_TARGET_LANGUAGES, LLM_TASK_VALUES, postprocess_result_with_llm
from src.modelCache import ModelCache
from src.presets import (
    DEFAULT_PRESET_NAME,
    copy_preset_as_custom,
    delete_custom_preset,
    get_preset_names,
    is_custom_preset_name,
    resolve_preset_values,
    save_custom_preset,
)
from src.prompts.jsonPromptStrategy import JsonPromptStrategy
from src.prompts.prependPromptStrategy import PrependPromptStrategy
from src.openaiApi import is_openai_api_enabled, register_openai_api
from src.source import AudioSource, get_audio_source_collection
from src.vadOptions import VadOptions
from src.vadParallel import ParallelContext, ParallelTranscription
from src.vocalIsolation import VOCAL_ISOLATION_VALUES, has_vocal_isolation_libraries, isolated_audio_context

# External programs
import ffmpeg

# UI
import gradio as gr

from src.download import ExceededMaximumDuration, download_url
from src.utils import get_max_line_width, optional_float, optional_int, slugify, str2bool, write_srt, write_vtt
from src.vad import AbstractTranscription, NonSpeechStrategy, PeriodicTranscriptionConfig, TranscriptionConfig, VadPeriodicTranscription, VadSileroTranscription, VadTenTranscription
from src.whisper.abstractWhisperContainer import AbstractWhisperContainer
from src.whisper.whisperFactory import create_whisper_container

# Configure more application defaults in config.json5

# Gradio seems to truncate files without keeping the extension, so we need to truncate the file prefix ourself 
MAX_FILE_PREFIX_LENGTH = 17

# Limit auto_parallel to a certain number of CPUs (specify vad_cpu_cores to get a higher number)
MAX_AUTO_CPU_CORES = 8

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large", "large-v1", "large-v2"]

class WhisperTranscriber:
    def __init__(self, input_audio_max_duration: float = None, vad_process_timeout: float = None, 
                 vad_cpu_cores: int = 1, delete_uploaded_files: bool = False, output_dir: str = None, 
                 app_config: ApplicationConfig = None):
        self.model_cache = ModelCache()
        self.parallel_device_list = None
        self.gpu_parallel_context = None
        self.cpu_parallel_context = None
        self.vad_process_timeout = vad_process_timeout
        self.vad_cpu_cores = vad_cpu_cores

        self.vad_model = None
        self.ten_vad_model = None
        self.inputAudioMaxDuration = input_audio_max_duration
        self.deleteUploadedFiles = delete_uploaded_files
        self.output_dir = output_dir

        # Support for diarization
        self.diarization: DiarizationContainer = None
        # Dictionary with parameters to pass to diarization.run - if None, diarization is not enabled
        self.diarization_kwargs = None
        self.app_config = app_config
        self.session_stats = []
        self.last_run_stats = None

    def record_run_stats(
        self,
        mode: str,
        model: str,
        audio_duration: float,
        elapsed_sec: float,
        segments_count: int,
        char_count: int,
        language: str = None,
    ):
        rtf_speedup = (audio_duration / elapsed_sec) if (audio_duration and audio_duration > 0 and elapsed_sec > 0) else None
        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "mode": mode,
            "model": model or "-",
            "audio_duration": float(audio_duration or 0.0),
            "elapsed_sec": float(elapsed_sec or 0.0),
            "rtf_speedup": rtf_speedup,
            "segments_count": int(segments_count or 0),
            "char_count": int(char_count or 0),
            "language": language or "-",
        }
        self.last_run_stats = entry
        self.session_stats.append(entry)

    def format_last_stats_md(self, ui_lang: str = "中文") -> str:
        from src.i18n import tr

        if not self.last_run_stats:
            return tr(ui_lang, "out_stats_empty")
        s = self.last_run_stats
        is_en = (ui_lang or "").strip().lower().startswith("en")
        dur_str = f"{s['audio_duration']:.1f}s" if s["audio_duration"] > 0 else "-"
        rtf_str = f"{s['rtf_speedup']:.1f}x" if s["rtf_speedup"] else "-"
        if is_en:
            return (
                f"📊 **Last Run** (`{s['time']}` · `{s['mode']}`) — "
                f"Model: `{s['model']}` | Audio: **{dur_str}** | Segments: **{s['segments_count']}** | "
                f"Chars: **{s['char_count']}** | Time: **{s['elapsed_sec']:.1f}s** | Speed: **{rtf_str}**"
            )
        return (
            f"📊 **本次统计**（`{s['time']}` · `{s['mode']}`）— "
            f"模型：`{s['model']}` ｜ 音频时长：**{dur_str}** ｜ 字幕条数：**{s['segments_count']}** ｜ "
            f"总字数：**{s['char_count']}** ｜ 耗时：**{s['elapsed_sec']:.1f}s** ｜ 实时倍率：**{rtf_str}**"
        )

    def format_dashboard_md(self, ui_lang: str = "中文") -> str:
        from src.hardware import detect_hardware, recommend_config

        is_en = (ui_lang or "").strip().lower().startswith("en")
        profile = detect_hardware(probe_python_libs=True)
        rec = recommend_config(profile)
        gpu_str = (
            f"{profile.primary_gpu.name} ({profile.primary_gpu.vram_gb:.1f} GB)"
            if profile.primary_gpu is not None
            else ("None (CPU)" if is_en else "无独立 GPU（CPU 模式）")
        )
        active_impl = self.app_config.whisper_implementation if self.app_config else "-"
        active_dev = self.app_config.device if self.app_config else "-"
        active_ct = self.app_config.compute_type if self.app_config else "-"
        active_diar_cfg = self.app_config.diarization_backend if self.app_config else DEFAULT_DIARIZATION_BACKEND
        resolved_diar = resolve_diarization_backend(
            active_diar_cfg,
            auth_token=self.app_config.auth_token if self.app_config else None,
        )
        active_diar_str = f"auto -> {resolved_diar}" if active_diar_cfg == "auto" else resolved_diar
        total_jobs = len(self.session_stats)
        total_audio = sum(x["audio_duration"] for x in self.session_stats)
        total_segs = sum(x["segments_count"] for x in self.session_stats)
        total_elapsed = sum(x["elapsed_sec"] for x in self.session_stats)

        if is_en:
            lines = [
                "### 🖥️ Hardware & Active Engine",
                f"- **OS / Arch**: `{profile.os_name} / {profile.arch}`" + (" (WSL2)" if profile.is_wsl else ""),
                f"- **CPU**: {profile.cpu_model} ({profile.physical_cores}C / {profile.logical_cores}T) · **RAM**: {profile.ram_gb:.1f} GB",
                f"- **GPU**: {gpu_str} · **Accelerator**: `{rec['accelerator']}`",
                f"- **Active Config**: implementation=`{active_impl}`, device=`{active_dev}`, compute_type=`{active_ct}`, diarization=`{active_diar_str}`",
                "",
                "### 📈 Session Summary",
                f"- **Completed Jobs**: `{total_jobs}` · **Total Audio**: `{total_audio:.1f}s` · **Total Segments**: `{total_segs}` · **Total Time**: `{total_elapsed:.1f}s`",
                "",
            ]
            if self.session_stats:
                lines.append("| Time | Mode | Model | Audio | Segments | Chars | Elapsed | Speedup |")
                lines.append("|---|---|---|---|---|---|---|---|")
                for s in reversed(self.session_stats[-20:]):
                    dur = f"{s['audio_duration']:.1f}s" if s["audio_duration"] > 0 else "-"
                    rtf = f"{s['rtf_speedup']:.1f}x" if s["rtf_speedup"] else "-"
                    lines.append(
                        f"| {s['time']} | {s['mode']} | `{s['model']}` | {dur} | {s['segments_count']} | {s['char_count']} | {s['elapsed_sec']:.1f}s | {rtf} |"
                    )
            else:
                lines.append("> No transcription or post-processing jobs completed in this session yet.")
        else:
            lines = [
                "### 🖥️ 本机硬件与当前引擎",
                f"- **系统平台**：`{profile.os_name} / {profile.arch}`" + ("（WSL2）" if profile.is_wsl else ""),
                f"- **处理器**：{profile.cpu_model}（{profile.physical_cores} 核 / {profile.logical_cores} 线程） · **内存**：{profile.ram_gb:.1f} GB",
                f"- **主显卡**：{gpu_str} · **推荐加速方案**：`{rec['accelerator']}`",
                f"- **当前生效配置**：引擎=`{active_impl}`，设备=`{active_dev}`，精度=`{active_ct}`，说话人分离=`{active_diar_str}`",
                "",
                "### 📈 本次会话累计统计",
                f"- **完成任务数**：`{total_jobs}` ｜ **累计音频时长**：`{total_audio:.1f}s` ｜ **累计生成字幕**：`{total_segs}` 条 ｜ **累计耗时**：`{total_elapsed:.1f}s`",
                "",
            ]
            if self.session_stats:
                lines.append("| 时间 | 模式 | 模型 | 音频时长 | 字幕条数 | 总字数 | 耗时 | 实时倍率 |")
                lines.append("|---|---|---|---|---|---|---|---|")
                for s in reversed(self.session_stats[-20:]):
                    dur = f"{s['audio_duration']:.1f}s" if s["audio_duration"] > 0 else "-"
                    rtf = f"{s['rtf_speedup']:.1f}x" if s["rtf_speedup"] else "-"
                    lines.append(
                        f"| {s['time']} | {s['mode']} | `{s['model']}` | {dur} | {s['segments_count']} | {s['char_count']} | {s['elapsed_sec']:.1f}s | {rtf} |"
                    )
            else:
                lines.append("> 当前会话尚无转写或后处理记录，完成一次任务后将自动展示明细。")
        return "\n".join(lines)

    def set_parallel_devices(self, vad_parallel_devices: str):
        self.parallel_device_list = [ device.strip() for device in vad_parallel_devices.split(",") ] if vad_parallel_devices else None

    def set_auto_parallel(self, auto_parallel: bool):
        if auto_parallel:
            if torch.cuda.is_available():
                self.parallel_device_list = [ str(gpu_id) for gpu_id in range(torch.cuda.device_count())]

            self.vad_cpu_cores = min(os.cpu_count(), MAX_AUTO_CPU_CORES)
            print("[Auto parallel] Using GPU devices " + str(self.parallel_device_list) + " and " + str(self.vad_cpu_cores) + " CPU cores for VAD/transcription.")

    def set_diarization(self, auth_token: str, enable_daemon_process: bool = True, backend: str = None, **kwargs):
        requested_backend = backend or (self.app_config.diarization_backend if self.app_config else DEFAULT_DIARIZATION_BACKEND)
        effective_backend = resolve_diarization_backend(requested_backend, auth_token=auth_token)
        if self.diarization is not None and self.diarization.backend != effective_backend:
            self.diarization.cleanup()
            self.diarization = None
        if self.diarization is None:
            self.diarization = DiarizationContainer(auth_token=auth_token, enable_daemon_process=enable_daemon_process, 
                                                    auto_cleanup_timeout_seconds=self.app_config.diarization_process_timeout, 
                                                    cache=self.model_cache, backend=effective_backend)
        # Set parameters
        self.diarization_kwargs = kwargs

    def unset_diarization(self):
        if self.diarization is not None:
            self.diarization.cleanup()
        self.diarization_kwargs = None

    # Entry function for the simple tab
    def transcribe_webui_simple(self, modelName, languageName, urlData, multipleFiles, microphoneData, task, 
                                vocal_isolation,
                                vad, vadMergeWindow, vadMaxMergeSize, 
                                word_timestamps: bool = False, highlight_words: bool = False, alignment: str = "none",
                                diarization: bool = False, diarization_backend: str = "auto", diarization_speakers: int = 2,
                                include_speaker_in_subtitles: bool = False,
                                llm_postprocess: bool = False, llm_task: str = "proofread", llm_target_language: str = "简体中文"):
        return self.transcribe_webui_simple_progress(modelName, languageName, urlData, multipleFiles, microphoneData, task, 
                                                     vocal_isolation,
                                                     vad, vadMergeWindow, vadMaxMergeSize, 
                                                     word_timestamps, highlight_words, alignment,
                                                     diarization, diarization_backend, diarization_speakers,
                                                     include_speaker_in_subtitles,
                                                     llm_postprocess, llm_task, llm_target_language)
    
    # Entry function for the simple tab progress
    def transcribe_webui_simple_progress(self, modelName, languageName, urlData, multipleFiles, microphoneData, task, 
                                         vocal_isolation,
                                         vad, vadMergeWindow, vadMaxMergeSize, 
                                         word_timestamps: bool = False, highlight_words: bool = False, alignment: str = "none",
                                         diarization: bool = False, diarization_backend: str = "auto", diarization_speakers: int = 2,
                                         include_speaker_in_subtitles: bool = False,
                                         llm_postprocess: bool = False, llm_task: str = "proofread", llm_target_language: str = "简体中文",
                                         progress=gr.Progress()):
        
        vadOptions = VadOptions(vad, vadMergeWindow, vadMaxMergeSize, self.app_config.vad_padding, self.app_config.vad_prompt_window, self.app_config.vad_initial_prompt_mode)

        if diarization:
            self.set_diarization(auth_token=self.app_config.auth_token, backend=diarization_backend, num_speakers=diarization_speakers)
        else:
            self.unset_diarization()

        return self.transcribe_webui(modelName, languageName, urlData, multipleFiles, microphoneData, task, vadOptions, 
                                     vocal_isolation=vocal_isolation,
                                     alignment=alignment,
                                     include_speaker_in_subtitles=include_speaker_in_subtitles,
                                     llm_postprocess=llm_postprocess,
                                     llm_task=llm_task,
                                     llm_target_language=llm_target_language,
                                     llm_api_base_url=self.app_config.llm_api_base_url,
                                     llm_api_key=self.app_config.llm_api_key,
                                     llm_model=self.app_config.llm_model,
                                     llm_prompt=self.app_config.llm_prompt,
                                     llm_timeout=self.app_config.llm_timeout,
                                     llm_batch_size=self.app_config.llm_batch_size,
                                     hotwords=self.app_config.hotwords,
                                     hallucination_silence_threshold=self.app_config.hallucination_silence_threshold,
                                     repetition_penalty=self.app_config.repetition_penalty,
                                     no_repeat_ngram_size=self.app_config.no_repeat_ngram_size,
                                     word_timestamps=word_timestamps, highlight_words=highlight_words, progress=progress)

    # Entry function for the full tab
    def transcribe_webui_full(self, modelName, languageName, urlData, multipleFiles, microphoneData, task, 
                              vocal_isolation,
                              vad, vadMergeWindow, vadMaxMergeSize, vadPadding, vadPromptWindow, vadInitialPromptMode, 
                              # Word timestamps & alignment
                              word_timestamps: bool, highlight_words: bool, alignment: str, prepend_punctuations: str, append_punctuations: str,
                              initial_prompt: str, hotwords: str, temperature: float, best_of: int, beam_size: int, patience: float, length_penalty: float, suppress_tokens: str, 
                              condition_on_previous_text: bool, fp16: bool, temperature_increment_on_fallback: float, 
                              compression_ratio_threshold: float, logprob_threshold: float, no_speech_threshold: float,
                              hallucination_silence_threshold: float, repetition_penalty: float, no_repeat_ngram_size: int,
                              diarization: bool = False, diarization_backend: str = "auto", diarization_speakers: int = 2, 
                              diarization_min_speakers = 1, diarization_max_speakers = 5, include_speaker_in_subtitles: bool = False,
                              llm_postprocess: bool = False, llm_task: str = "proofread", llm_target_language: str = "简体中文",
                              llm_api_base_url: str = "", llm_api_key: str = "", llm_model: str = "", llm_prompt: str = "",
                              llm_timeout: float = 300.0, llm_batch_size: int = 0):
        
        return self.transcribe_webui_full_progress(modelName, languageName, urlData, multipleFiles, microphoneData, task, 
                                vocal_isolation,
                                vad, vadMergeWindow, vadMaxMergeSize, vadPadding, vadPromptWindow, vadInitialPromptMode,
                                word_timestamps, highlight_words, alignment, prepend_punctuations, append_punctuations,
                                initial_prompt, hotwords, temperature, best_of, beam_size, patience, length_penalty, suppress_tokens,
                                condition_on_previous_text, fp16, temperature_increment_on_fallback,
                                compression_ratio_threshold, logprob_threshold, no_speech_threshold,
                                hallucination_silence_threshold, repetition_penalty, no_repeat_ngram_size,
                                diarization, diarization_backend, diarization_speakers, 
                                diarization_min_speakers, diarization_max_speakers, include_speaker_in_subtitles,
                                llm_postprocess, llm_task, llm_target_language, llm_api_base_url, llm_api_key, llm_model, llm_prompt,
                                llm_timeout, llm_batch_size)

    # Entry function for the full tab with progress
    def transcribe_webui_full_progress(self, modelName, languageName, urlData, multipleFiles, microphoneData, task, 
                                        vocal_isolation,
                                        vad, vadMergeWindow, vadMaxMergeSize, vadPadding, vadPromptWindow, vadInitialPromptMode,
                                        # Word timestamps & alignment
                                        word_timestamps: bool, highlight_words: bool, alignment: str, prepend_punctuations: str, append_punctuations: str,   
                                        initial_prompt: str, hotwords: str, temperature: float, best_of: int, beam_size: int, patience: float, length_penalty: float, suppress_tokens: str, 
                                        condition_on_previous_text: bool, fp16: bool, temperature_increment_on_fallback: float, 
                                        compression_ratio_threshold: float, logprob_threshold: float, no_speech_threshold: float, 
                                        hallucination_silence_threshold: float, repetition_penalty: float, no_repeat_ngram_size: int,
                                        diarization: bool = False, diarization_backend: str = "auto", diarization_speakers: int = 2, 
                                        diarization_min_speakers = 1, diarization_max_speakers = 5, include_speaker_in_subtitles: bool = False,
                                        llm_postprocess: bool = False, llm_task: str = "proofread", llm_target_language: str = "简体中文",
                                        llm_api_base_url: str = "", llm_api_key: str = "", llm_model: str = "", llm_prompt: str = "",
                                        llm_timeout: float = 300.0, llm_batch_size: int = 0,
                                        progress=gr.Progress()):

        # Handle temperature_increment_on_fallback
        if temperature_increment_on_fallback is not None:
            temperature = tuple(np.arange(temperature, 1.0 + 1e-6, temperature_increment_on_fallback))
        else:
            temperature = [temperature]

        vadOptions = VadOptions(vad, vadMergeWindow, vadMaxMergeSize, vadPadding, vadPromptWindow, vadInitialPromptMode)

        # Set diarization
        if diarization:
            self.set_diarization(auth_token=self.app_config.auth_token, backend=diarization_backend, num_speakers=diarization_speakers, 
                                 min_speakers=diarization_min_speakers, max_speakers=diarization_max_speakers)
        else:
            self.unset_diarization()

        return self.transcribe_webui(modelName, languageName, urlData, multipleFiles, microphoneData, task, vadOptions,
                                     vocal_isolation=vocal_isolation,
                                     alignment=alignment,
                                     include_speaker_in_subtitles=include_speaker_in_subtitles,
                                     llm_postprocess=llm_postprocess,
                                     llm_task=llm_task,
                                     llm_target_language=llm_target_language,
                                     llm_api_base_url=llm_api_base_url or self.app_config.llm_api_base_url,
                                     llm_api_key=llm_api_key or self.app_config.llm_api_key,
                                     llm_model=llm_model or self.app_config.llm_model,
                                     llm_prompt=llm_prompt or self.app_config.llm_prompt,
                                     llm_timeout=llm_timeout if llm_timeout is not None else self.app_config.llm_timeout,
                                     llm_batch_size=int(llm_batch_size) if llm_batch_size is not None else self.app_config.llm_batch_size,
                                     initial_prompt=initial_prompt, hotwords=hotwords, temperature=temperature, best_of=best_of, beam_size=beam_size, patience=patience, length_penalty=length_penalty, suppress_tokens=suppress_tokens,
                                     condition_on_previous_text=condition_on_previous_text, fp16=fp16,
                                     compression_ratio_threshold=compression_ratio_threshold, logprob_threshold=logprob_threshold, no_speech_threshold=no_speech_threshold, 
                                     hallucination_silence_threshold=hallucination_silence_threshold, repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
                                     word_timestamps=word_timestamps, prepend_punctuations=prepend_punctuations, append_punctuations=append_punctuations, highlight_words=highlight_words,
                                     progress=progress)

    # Perform alignment, diarization, and/or LLM proofreading/translation on an existing JSON/SRT file
    def perform_extra(self, languageName, urlData, singleFile, whisper_file: str, 
                      highlight_words: bool = False, alignment: str = "none",
                      diarization: bool = False, diarization_backend: str = "auto", diarization_speakers: int = 2,
                      diarization_min_speakers = 1, diarization_max_speakers = 5, include_speaker_in_subtitles: bool = False,
                      llm_postprocess: bool = False, llm_task: str = "proofread", llm_target_language: str = "简体中文",
                      llm_api_base_url: str = "", llm_api_key: str = "", llm_model: str = "", llm_prompt: str = "",
                      llm_timeout: float = 300.0, llm_batch_size: int = 0,
                      progress=gr.Progress()):
    
        if whisper_file is None:
            raise ValueError("whisper_file is required")

        # Set diarization
        if diarization:
            self.set_diarization(auth_token=self.app_config.auth_token, backend=diarization_backend, num_speakers=diarization_speakers, 
                                min_speakers=diarization_min_speakers, max_speakers=diarization_max_speakers)
        else:
            self.unset_diarization()

        def _llm_progress(ratio: float, desc: str):
            if progress is not None:
                progress(ratio, desc=desc)

        def _run_llm(result: dict):
            if llm_postprocess:
                return postprocess_result_with_llm(
                    result,
                    enabled=True,
                    api_base_url=llm_api_base_url or self.app_config.llm_api_base_url,
                    api_key=llm_api_key or self.app_config.llm_api_key,
                    model=llm_model or self.app_config.llm_model,
                    custom_prompt=llm_prompt or self.app_config.llm_prompt,
                    task=llm_task or self.app_config.llm_task,
                    target_language=llm_target_language or self.app_config.llm_target_language,
                    batch_size=int(llm_batch_size) if llm_batch_size is not None else self.app_config.llm_batch_size,
                    timeout=llm_timeout if llm_timeout is not None else self.app_config.llm_timeout,
                    progress_callback=_llm_progress,
                )
            return result

        # Allow subtitle-only LLM proofreading/translation without uploading an audio file
        whisper_path = whisper_file.name if hasattr(whisper_file, "name") else str(whisper_file)
        needs_audio = bool((alignment and alignment != "none") or diarization)
        has_audio = bool(singleFile or (urlData and len(urlData.strip()) > 0))
        if not has_audio and not needs_audio:
            t_start = time.perf_counter()
            result = load_transcript(whisper_path)
            if "language" not in result:
                result["language"] = None if (not languageName or languageName in ("自动检测", "Auto Detect")) else languageName
            result = _run_llm(result)
            downloadDirectory = tempfile.mkdtemp()
            outputDirectory = self.output_dir if self.output_dir is not None else downloadDirectory
            filePrefix = slugify(pathlib.Path(whisper_path).stem, allow_unicode=True) or "subtitle"
            out_files, out_text, out_vtt = self.write_result(result, filePrefix, outputDirectory, highlight_words, include_speaker=include_speaker_in_subtitles)
            self.record_run_stats(
                mode=f"LLM-{llm_task or self.app_config.llm_task}",
                model=llm_model or self.app_config.llm_model,
                audio_duration=0.0,
                elapsed_sec=time.perf_counter() - t_start,
                segments_count=len(result.get("segments") or []),
                char_count=len(out_text or ""),
                language=result.get("language"),
            )
            return out_files, out_text, out_vtt
        
        def custom_transcribe_file(source: AudioSource):
            result = load_transcript(whisper_path)
            
            # Set language if not set
            if not "language" in result:
                result["language"] = None if (not languageName or languageName in ("自动检测", "Auto Detect")) else languageName

            # Optional forced alignment
            if alignment and alignment != "none":
                result = align_result(source.source_path, result, mode=alignment)

            # Mark speakers
            result = self._handle_diarization(source.source_path, result)

            # Optional LLM proofreading / translation
            return _run_llm(result)
        
        multipleFiles = [singleFile] if singleFile else None
        
        # Will return download, text, vtt
        return self.transcribe_webui("base", "", urlData, multipleFiles, None, None, None, 
                                       progress=progress, highlight_words=highlight_words,
                                       include_speaker_in_subtitles=include_speaker_in_subtitles,
                                       override_transcribe_file=custom_transcribe_file, override_max_sources=1)

    def transcribe_webui(self, modelName, languageName, urlData, multipleFiles, microphoneData, task, 
                         vadOptions: VadOptions, progress: gr.Progress = None, highlight_words: bool = False, 
                         include_speaker_in_subtitles: bool = None,
                         override_transcribe_file: Callable[[AudioSource], dict] = None, override_max_sources = None,
                         **decodeOptions: dict):
        try:
            sources = self.__get_source(urlData, multipleFiles, microphoneData)

            if override_max_sources is not None and len(sources) > override_max_sources:
                raise ValueError("Maximum number of sources is " + str(override_max_sources) + ", but " + str(len(sources)) + " were provided")

            try:
                t_start = time.perf_counter()
                selectedLanguage = (
                    languageName.lower()
                    if languageName and languageName not in ("自动检测", "Auto Detect") and len(languageName) > 0
                    else None
                )
                selectedModel = modelName if modelName is not None else "base"

                if override_transcribe_file is None:
                    model = create_whisper_container(whisper_implementation=self.app_config.whisper_implementation, 
                                                    model_name=selectedModel, compute_type=self.app_config.compute_type, 
                                                    cache=self.model_cache, models=self.app_config.models)
                else:
                    model = None

                # Result
                download = []
                zip_file_lookup = {}
                text = ""
                vtt = ""

                # Write result
                downloadDirectory = tempfile.mkdtemp()
                source_index = 0

                outputDirectory = self.output_dir if self.output_dir is not None else downloadDirectory

                # Progress
                total_duration = sum([source.get_audio_duration() for source in sources])
                current_progress = 0

                # A listener that will report progress to Gradio
                root_progress_listener = self._create_progress_listener(progress)

                total_segments_count = 0
                detected_lang_last = None

                # Execute whisper
                for source in sources:
                    source_prefix = ""
                    source_audio_duration = source.get_audio_duration()

                    if (len(sources) > 1):
                        # Prefix (minimum 2 digits)
                        source_index += 1
                        source_prefix = str(source_index).zfill(2) + "_"
                        print("Transcribing ", source.source_path)

                    scaled_progress_listener = SubTaskProgressListener(root_progress_listener, 
                                                   base_task_total=total_duration,
                                                   sub_task_start=current_progress,
                                                   sub_task_total=source_audio_duration)

                    # Transcribe using the override function if specified
                    if override_transcribe_file is None:
                        llm_progress_cb = (
                            (lambda ratio, desc: progress(ratio, desc=desc))
                            if progress is not None
                            else None
                        )
                        result = self.transcribe_file(
                            model, source.source_path, selectedLanguage, task, vadOptions,
                            scaled_progress_listener, llm_progress_callback=llm_progress_cb, **decodeOptions
                        )
                    else:
                        result = override_transcribe_file(source)

                    filePrefix = slugify(source_prefix + source.get_short_name(), allow_unicode=True)
                    total_segments_count += len(result.get("segments") or [])
                    if result.get("language"):
                        detected_lang_last = result.get("language")

                    # Update progress
                    current_progress += source_audio_duration

                    effective_include_speaker = (
                        include_speaker_in_subtitles
                        if include_speaker_in_subtitles is not None
                        else (self.app_config.include_speaker_in_subtitles if self.app_config else False)
                    )
                    source_download, source_text, source_vtt = self.write_result(
                        result, filePrefix, outputDirectory, highlight_words, include_speaker=effective_include_speaker
                    )

                    if len(sources) > 1:
                        # Add new line separators
                        if (len(source_text) > 0):
                            source_text += os.linesep + os.linesep
                        if (len(source_vtt) > 0):
                            source_vtt += os.linesep + os.linesep

                        # Append file name to source text too
                        source_text = source.get_full_name() + ":" + os.linesep + source_text
                        source_vtt = source.get_full_name() + ":" + os.linesep + source_vtt

                    # Add to result
                    download.extend(source_download)
                    text += source_text
                    vtt += source_vtt

                    if (len(sources) > 1):
                        # Zip files support at least 260 characters, but we'll play it safe and use 200
                        zipFilePrefix = slugify(source_prefix + source.get_short_name(max_length=200), allow_unicode=True)

                        # File names in ZIP file can be longer
                        for source_download_file in source_download:
                            # Get file postfix (after last -)
                            filePostfix = os.path.basename(source_download_file).split("-")[-1]
                            zip_file_name = zipFilePrefix + "-" + filePostfix
                            zip_file_lookup[source_download_file] = zip_file_name

                # Create zip file from all sources
                if len(sources) > 1:
                    downloadAllPath = os.path.join(downloadDirectory, "All_Output-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".zip")

                    with zipfile.ZipFile(downloadAllPath, 'w', zipfile.ZIP_DEFLATED) as zip:
                        for download_file in download:
                            # Get file name from lookup
                            zip_file_name = zip_file_lookup.get(download_file, os.path.basename(download_file))
                            zip.write(download_file, arcname=zip_file_name)

                    download.insert(0, downloadAllPath)

                self.record_run_stats(
                    mode="postprocess" if override_transcribe_file is not None else (task or "transcribe"),
                    model=selectedModel,
                    audio_duration=total_duration,
                    elapsed_sec=time.perf_counter() - t_start,
                    segments_count=total_segments_count,
                    char_count=len(text or ""),
                    language=detected_lang_last or selectedLanguage,
                )

                return download, text, vtt

            finally:
                # Cleanup source
                if self.deleteUploadedFiles:
                    for source in sources:
                        print("Deleting source file " + source.source_path)

                        try:
                            os.remove(source.source_path)
                        except Exception as e:
                            # Ignore error - it's just a cleanup
                            print("Error deleting source file " + source.source_path + ": " + str(e))
        
        except ExceededMaximumDuration as e:
            return [], ("[ERROR]: Maximum remote video length is " + str(e.maxDuration) + "s, file was " + str(e.videoDuration) + "s"), "[ERROR]"

    def transcribe_file(self, model: AbstractWhisperContainer, audio_path: str, language: str, task: str = None, 
                        vadOptions: VadOptions = VadOptions(), 
                        progressListener: ProgressListener = None, **decodeOptions: dict):
        alignment = decodeOptions.pop("alignment", None)
        if alignment is None and self.app_config is not None:
            alignment = self.app_config.alignment

        llm_postprocess = decodeOptions.pop("llm_postprocess", None)
        if llm_postprocess is None and self.app_config is not None:
            llm_postprocess = self.app_config.llm_postprocess
        llm_task = decodeOptions.pop("llm_task", None) or (self.app_config.llm_task if self.app_config else "proofread")
        llm_target_language = decodeOptions.pop("llm_target_language", None) or (self.app_config.llm_target_language if self.app_config else "简体中文")
        llm_api_base_url = decodeOptions.pop("llm_api_base_url", None) or (self.app_config.llm_api_base_url if self.app_config else None)
        llm_api_key = decodeOptions.pop("llm_api_key", None) or (self.app_config.llm_api_key if self.app_config else None)
        llm_model = decodeOptions.pop("llm_model", None) or (self.app_config.llm_model if self.app_config else None)
        llm_prompt = decodeOptions.pop("llm_prompt", None) or (self.app_config.llm_prompt if self.app_config else None)
        llm_timeout = decodeOptions.pop("llm_timeout", None)
        if llm_timeout is None and self.app_config is not None:
            llm_timeout = self.app_config.llm_timeout
        llm_batch_size = decodeOptions.pop("llm_batch_size", None)
        if llm_batch_size is None and self.app_config is not None:
            llm_batch_size = self.app_config.llm_batch_size
        llm_progress_callback = decodeOptions.pop("llm_progress_callback", None)

        result = self.transcribe_audio(model, audio_path, language, task, vadOptions, progressListener, **decodeOptions)

        # Optional word-level forced alignment (runs before diarization so speaker turns align to exact word boundaries)
        if alignment and alignment != "none":
            result = align_result(audio_path, result, mode=alignment)

        # Diarization (word-level attribution & turn splitting when word timestamps are present)
        result = self._handle_diarization(audio_path, result)

        # Optional LLM proofreading / translation via custom OpenAI-compatible API
        if llm_postprocess:
            result = postprocess_result_with_llm(
                result,
                enabled=True,
                api_base_url=llm_api_base_url,
                api_key=llm_api_key,
                model=llm_model,
                custom_prompt=llm_prompt,
                task=llm_task,
                target_language=llm_target_language,
                batch_size=llm_batch_size,
                timeout=llm_timeout,
                progress_callback=llm_progress_callback,
            )
        return result

    # Transcribes without diarization, which depends on the state set by the UI
    def transcribe_audio(self, model: AbstractWhisperContainer, audio_path: str, language: str, task: str = None, 
                         vadOptions: VadOptions = VadOptions(), 
                         progressListener: ProgressListener = None, **decodeOptions: dict):
        
        initial_prompt = decodeOptions.pop('initial_prompt', None)
        vocal_isolation = decodeOptions.pop('vocal_isolation', None)
        if vocal_isolation is None and self.app_config is not None:
            vocal_isolation = self.app_config.vocal_isolation

        if progressListener is None:
            # Default progress listener
            progressListener = ProgressListener()

        if ('task' in decodeOptions):
            task = decodeOptions.pop('task')

        initial_prompt_mode = vadOptions.vadInitialPromptMode

        # Set default initial prompt mode
        if (initial_prompt_mode is None):
            initial_prompt_mode = VadInitialPromptMode.PREPREND_FIRST_SEGMENT

        if (initial_prompt_mode == VadInitialPromptMode.PREPEND_ALL_SEGMENTS or 
            initial_prompt_mode == VadInitialPromptMode.PREPREND_FIRST_SEGMENT):
            # Prepend initial prompt
            prompt_strategy = PrependPromptStrategy(initial_prompt, initial_prompt_mode)
        elif (vadOptions.vadInitialPromptMode == VadInitialPromptMode.JSON_PROMPT_MODE):
            # Use a JSON format to specify the prompt for each segment
            prompt_strategy = JsonPromptStrategy(initial_prompt)
        else:
            raise ValueError("Invalid vadInitialPromptMode: " + initial_prompt_mode)

        # Callable for processing an audio file
        whisperCallable = model.create_callback(language, task, prompt_strategy=prompt_strategy, **decodeOptions)

        with isolated_audio_context(audio_path, vocal_isolation) as processed_audio_path:
            # The results
            if (vadOptions.vad == 'ten-vad'):
                # TEN-VAD where non-speech gaps are transcribed
                process_gaps = self._create_ten_config(NonSpeechStrategy.CREATE_SEGMENT, vadOptions)
                result = self.process_vad(processed_audio_path, whisperCallable, self.ten_vad_model, process_gaps, progressListener=progressListener)
            elif (vadOptions.vad == 'ten-vad-skip-gaps'):
                # TEN-VAD where non-speech gaps are simply ignored
                skip_gaps = self._create_ten_config(NonSpeechStrategy.SKIP, vadOptions)
                result = self.process_vad(processed_audio_path, whisperCallable, self.ten_vad_model, skip_gaps, progressListener=progressListener)
            elif (vadOptions.vad == 'ten-vad-expand-into-gaps'):
                # TEN-VAD where speech segments are expanded into non-speech gaps
                expand_gaps = self._create_ten_config(NonSpeechStrategy.EXPAND_SEGMENT, vadOptions)
                result = self.process_vad(processed_audio_path, whisperCallable, self.ten_vad_model, expand_gaps, progressListener=progressListener)
            elif (vadOptions.vad == 'silero-vad'):
                # Silero VAD where non-speech gaps are transcribed
                process_gaps = self._create_silero_config(NonSpeechStrategy.CREATE_SEGMENT, vadOptions)
                result = self.process_vad(processed_audio_path, whisperCallable, self.vad_model, process_gaps, progressListener=progressListener)
            elif (vadOptions.vad == 'silero-vad-skip-gaps'):
                # Silero VAD where non-speech gaps are simply ignored
                skip_gaps = self._create_silero_config(NonSpeechStrategy.SKIP, vadOptions)
                result = self.process_vad(processed_audio_path, whisperCallable, self.vad_model, skip_gaps, progressListener=progressListener)
            elif (vadOptions.vad == 'silero-vad-expand-into-gaps'):
                # Use Silero VAD where speech-segments are expanded into non-speech gaps
                expand_gaps = self._create_silero_config(NonSpeechStrategy.EXPAND_SEGMENT, vadOptions)
                result = self.process_vad(processed_audio_path, whisperCallable, self.vad_model, expand_gaps, progressListener=progressListener)
            elif (vadOptions.vad == 'periodic-vad'):
                # Very simple VAD - mark every N seconds as speech.
                periodic_vad = VadPeriodicTranscription()
                period_config = PeriodicTranscriptionConfig(periodic_duration=vadOptions.vadMaxMergeSize, max_prompt_window=vadOptions.vadPromptWindow)
                result = self.process_vad(processed_audio_path, whisperCallable, periodic_vad, period_config, progressListener=progressListener)

            else:
                if (self._has_parallel_devices()):
                    # Use a simple period transcription instead, as we need to use the parallel context
                    periodic_vad = VadPeriodicTranscription()
                    period_config = PeriodicTranscriptionConfig(periodic_duration=math.inf, max_prompt_window=1)

                    result = self.process_vad(processed_audio_path, whisperCallable, periodic_vad, period_config, progressListener=progressListener)
                else:
                    # Default (no VAD)
                    result = whisperCallable.invoke(processed_audio_path, 0, None, None, progress_listener=progressListener)
        
        return result

    def _handle_diarization(self, audio_path: str, input: dict):
        if self.diarization and self.diarization_kwargs:
            print("Diarizing ", audio_path)
            diarization_result = list(self.diarization.run(audio_path, **self.diarization_kwargs))

            # Print result
            print("Diarization result: ")
            for entry in diarization_result:
                print(f"  start={entry.start:.1f}s stop={entry.end:.1f}s speaker_{entry.speaker}")

            # Add speakers to result
            input = self.diarization.mark_speakers(diarization_result, input)

        return input

    def _create_progress_listener(self, progress: gr.Progress):
        if (progress is None):
            # Dummy progress listener
            return ProgressListener()
        
        class ForwardingProgressListener(ProgressListener):
            def __init__(self, progress: gr.Progress):
                self.progress = progress

            def on_progress(self, current: Union[int, float], total: Union[int, float]):
                # From 0 to 1
                self.progress(current / total)

            def on_finished(self):
                self.progress(1)

        return ForwardingProgressListener(progress)

    def process_vad(self, audio_path, whisperCallable, vadModel: AbstractTranscription, vadConfig: TranscriptionConfig, 
                    progressListener: ProgressListener = None):
        if (not self._has_parallel_devices()):
            # No parallel devices, so just run the VAD and Whisper in sequence
            return vadModel.transcribe(audio_path, whisperCallable, vadConfig, progressListener=progressListener)

        gpu_devices = self.parallel_device_list

        if (gpu_devices is None or len(gpu_devices) == 0):
            # No GPU devices specified, pass the current environment variable to the first GPU process. This may be NULL.
            gpu_devices = [os.environ.get("CUDA_VISIBLE_DEVICES", None)]

        # Create parallel context if needed
        if (self.gpu_parallel_context is None):
            # Create a context wih processes and automatically clear the pool after 1 hour of inactivity
            self.gpu_parallel_context = ParallelContext(num_processes=len(gpu_devices), auto_cleanup_timeout_seconds=self.vad_process_timeout)
        # We also need a CPU context for the VAD
        if (self.cpu_parallel_context is None):
            self.cpu_parallel_context = ParallelContext(num_processes=self.vad_cpu_cores, auto_cleanup_timeout_seconds=self.vad_process_timeout)

        parallel_vad = ParallelTranscription()
        return parallel_vad.transcribe_parallel(transcription=vadModel, audio=audio_path, whisperCallable=whisperCallable,  
                                                config=vadConfig, cpu_device_count=self.vad_cpu_cores, gpu_devices=gpu_devices, 
                                                cpu_parallel_context=self.cpu_parallel_context, gpu_parallel_context=self.gpu_parallel_context, 
                                                progress_listener=progressListener) 

    def _has_parallel_devices(self):
        return (self.parallel_device_list is not None and len(self.parallel_device_list) > 0) or self.vad_cpu_cores > 1

    def _concat_prompt(self, prompt1, prompt2):
        if (prompt1 is None):
            return prompt2
        elif (prompt2 is None):
            return prompt1
        else:
            return prompt1 + " " + prompt2

    def _create_silero_config(self, non_speech_strategy: NonSpeechStrategy, vadOptions: VadOptions):
        # Use Silero VAD 
        if (self.vad_model is None):
            self.vad_model = VadSileroTranscription()

        config = TranscriptionConfig(non_speech_strategy = non_speech_strategy, 
                max_silent_period=vadOptions.vadMergeWindow, max_merge_size=vadOptions.vadMaxMergeSize, 
                segment_padding_left=vadOptions.vadPadding, segment_padding_right=vadOptions.vadPadding, 
                max_prompt_window=vadOptions.vadPromptWindow)

        return config

    def _create_ten_config(self, non_speech_strategy: NonSpeechStrategy, vadOptions: VadOptions):
        # Use TEN-VAD (via sherpa-onnx)
        if (self.ten_vad_model is None):
            self.ten_vad_model = VadTenTranscription()

        config = TranscriptionConfig(non_speech_strategy = non_speech_strategy, 
                max_silent_period=vadOptions.vadMergeWindow, max_merge_size=vadOptions.vadMaxMergeSize, 
                segment_padding_left=vadOptions.vadPadding, segment_padding_right=vadOptions.vadPadding, 
                max_prompt_window=vadOptions.vadPromptWindow)

        return config

    def write_result(self, result: dict, source_name: str, output_dir: str, highlight_words: bool = False, include_speaker: bool = False):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        text = result["text"]
        language = result["language"] if "language" in result else None
        languageMaxLineWidth = self.__get_max_line_width(language)

        # We always create the JSON file for debugging purposes
        json_result = json.dumps(result, indent=4, ensure_ascii=False)
        json_file = self.__create_file(json_result, output_dir, source_name + "-result.json")
        print("Created JSON file " + json_file)

        print("Max line width " + str(languageMaxLineWidth))
        vtt = self.__get_subs(result["segments"], "vtt", languageMaxLineWidth, highlight_words=highlight_words, include_speaker=include_speaker)
        srt = self.__get_subs(result["segments"], "srt", languageMaxLineWidth, highlight_words=highlight_words, include_speaker=include_speaker)

        output_files = []
        output_files.append(self.__create_file(srt, output_dir, source_name + "-subs.srt"));
        output_files.append(self.__create_file(vtt, output_dir, source_name + "-subs.vtt"));
        output_files.append(self.__create_file(text, output_dir, source_name + "-transcript.txt"));
        output_files.append(json_file)

        return output_files, text, vtt

    def clear_cache(self):
        self.model_cache.clear()
        self.vad_model = None
        self.ten_vad_model = None

    def __get_source(self, urlData, multipleFiles, microphoneData):
        return get_audio_source_collection(urlData, multipleFiles, microphoneData, self.inputAudioMaxDuration)

    def __get_max_line_width(self, language: str) -> int:
        return get_max_line_width(language)

    def __get_subs(self, segments: Iterator[dict], format: str, maxLineWidth: int, highlight_words: bool = False, include_speaker: bool = False) -> str:
        segmentStream = StringIO()

        if format == 'vtt':
            write_vtt(segments, file=segmentStream, maxLineWidth=maxLineWidth, highlight_words=highlight_words, include_speaker=include_speaker)
        elif format == 'srt':
            write_srt(segments, file=segmentStream, maxLineWidth=maxLineWidth, highlight_words=highlight_words, include_speaker=include_speaker)
        else:
            raise Exception("Unknown format " + format)

        segmentStream.seek(0)
        return segmentStream.read()

    def __create_file(self, text: str, directory: str, fileName: str) -> str:
        # Write the text to a file
        with open(os.path.join(directory, fileName), 'w+', encoding="utf-8") as file:
            file.write(text)

        return file.name

    def close(self):
        print("Closing parallel contexts")
        self.clear_cache()

        if (self.gpu_parallel_context is not None):
            self.gpu_parallel_context.close()
        if (self.cpu_parallel_context is not None):
            self.cpu_parallel_context.close()

        # Cleanup diarization
        if (self.diarization is not None):
            self.diarization.cleanup()
            self.diarization = None

def create_ui(app_config: ApplicationConfig):
    from src.ui import build_demo

    ui = WhisperTranscriber(
        app_config.input_audio_max_duration,
        app_config.vad_process_timeout,
        app_config.vad_cpu_cores,
        app_config.delete_uploaded_files,
        app_config.output_dir,
        app_config,
    )

    # Specify a list of devices to use for parallel processing
    ui.set_parallel_devices(app_config.vad_parallel_devices)
    ui.set_auto_parallel(app_config.auto_parallel)

    demo, is_queue_mode = build_demo(ui, app_config)

    # Queue up the demo (Gradio 5 default_concurrency_limit)
    if is_queue_mode:
        demo.queue(default_concurrency_limit=app_config.queue_concurrency_count)
        print("Queue mode enabled (concurrency count: " + str(app_config.queue_concurrency_count) + ")")
    else:
        print("Queue mode disabled - progress bars will not be shown.")

    # Don't block yet, so that the OpenAI-compatible API can be added to the server
    app, _, _ = demo.launch(
        share=app_config.share,
        server_name=app_config.server_name,
        server_port=app_config.server_port,
        root_path=app_config.server_root,
        prevent_thread_lock=True,
    )
    if is_openai_api_enabled(app_config):
        openai_api = register_openai_api(app, ui, app_config)
    else:
        openai_api = None
        print("OpenAI-compatible transcription API disabled (set an API key, or --openai_api True, to serve it)")

    demo.block_thread()

    # Clean up
    if openai_api is not None:
        openai_api.close()
    ui.close()

if __name__ == '__main__':
    default_app_config = ApplicationConfig.create_default()
    whisper_models = default_app_config.get_model_names()

    # Environment variable overrides
    default_whisper_implementation = os.environ.get("WHISPER_IMPLEMENTATION", default_app_config.whisper_implementation)

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input_audio_max_duration", type=int, default=default_app_config.input_audio_max_duration, \
                        help="Maximum audio file length in seconds, or -1 for no limit.") # 600
    parser.add_argument("--share", type=bool, default=default_app_config.share, \
                        help="True to share the app on HuggingFace.") # False
    parser.add_argument("--server_name", type=str, default=default_app_config.server_name, \
                        help="The host or IP to bind to. If None, bind to localhost.") # None
    parser.add_argument("--server_port", type=int, default=default_app_config.server_port, \
                        help="The port to bind to.") # 7860
    parser.add_argument("--server_root", type=str, default=default_app_config.server_root, \
                        help="The root path to bind to.") # Empty
    parser.add_argument("--queue_concurrency_count", type=int, default=default_app_config.queue_concurrency_count, \
                        help="The number of concurrent requests to process.") # 1
    parser.add_argument("--openai_api", type=str2bool, default=default_app_config.openai_api, \
                        help="Whether to serve an OpenAI-compatible transcription endpoint at /v1/audio/transcriptions. By default it is served only when an API key is set.") # None
    # The default is resolved after parsing, so that --help doesn't print the key
    parser.add_argument("--api_key", type=str, default=None, \
                        help="If set, the OpenAI-compatible endpoint requires \"Authorization: Bearer <api_key>\". Defaults to the WHISPER_WEBUI_API_KEY environment variable, then api_key in the config.")
    parser.add_argument("--default_model_name", "--model", type=str, choices=whisper_models, default=default_app_config.default_model_name, \
                        help="The default model name.") # medium
    parser.add_argument("--default_vad", type=str, choices=VAD_CHOICES, default=default_app_config.default_vad, \
                        help="The default VAD.") # ten-vad
    parser.add_argument("--vocal_isolation", type=str, choices=VOCAL_ISOLATION_VALUES, default=default_app_config.vocal_isolation, \
                        help="Optional vocal isolation / denoising preprocessing before VAD.") # none
    parser.add_argument("--hotwords", type=str, default=default_app_config.hotwords, \
                        help="Optional hotwords/phrases for faster-whisper.")
    parser.add_argument("--hallucination_silence_threshold", type=optional_float, default=default_app_config.hallucination_silence_threshold, \
                        help="Skip silent periods longer than this (in seconds) when hallucination is detected (faster-whisper + word timestamps).")
    parser.add_argument("--repetition_penalty", type=float, default=default_app_config.repetition_penalty, \
                        help="Penalty (>1.0) applied to repeated tokens (faster-whisper).")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=default_app_config.no_repeat_ngram_size, \
                        help="Prevent repeating n-grams of this size (faster-whisper, 0 disables).")
    parser.add_argument("--vad_initial_prompt_mode", type=str, default=default_app_config.vad_initial_prompt_mode, choices=VAD_INITIAL_PROMPT_MODE_VALUES, \
                        help="Whether or not to prepend the initial prompt to each VAD segment (prepend_all_segments), or just the first segment (prepend_first_segment)") # prepend_first_segment
    parser.add_argument("--vad_parallel_devices", type=str, default=default_app_config.vad_parallel_devices, \
                        help="A commma delimited list of CUDA devices to use for parallel processing. If None, disable parallel processing.") # ""
    parser.add_argument("--vad_cpu_cores", type=int, default=default_app_config.vad_cpu_cores, \
                        help="The number of CPU cores to use for VAD pre-processing.") # 1
    parser.add_argument("--vad_process_timeout", type=float, default=default_app_config.vad_process_timeout, \
                        help="The number of seconds before inactivate processes are terminated. Use 0 to close processes immediately, or None for no timeout.") # 1800
    parser.add_argument("--auto_parallel", type=bool, default=default_app_config.auto_parallel, \
                        help="True to use all available GPUs and CPU cores for processing. Use vad_cpu_cores/vad_parallel_devices to specify the number of CPU cores/GPUs to use.") # False
    parser.add_argument("--output_dir", "-o", type=str, default=default_app_config.output_dir, \
                        help="directory to save the outputs")
    parser.add_argument("--whisper_implementation", type=str, default=default_whisper_implementation, choices=["whisper", "faster-whisper", "parakeet", "qwen3-asr", "sensevoice"],\
                        help="the ASR implementation to use (parakeet, qwen3-asr, and sensevoice models also auto-route by model name)")
    parser.add_argument("--compute_type", type=str, default=default_app_config.compute_type, choices=["default", "auto", "int8", "int8_float16", "int16", "float16", "float32"], \
                        help="the compute type to use for inference")
    parser.add_argument("--alignment", type=str, default=default_app_config.alignment, choices=ALIGNMENT_VALUES, \
                        help="optional word-level forced alignment ('none' or 'mms-fa')")
    parser.add_argument("--threads", type=optional_int, default=0, 
                        help="number of threads used by torch for CPU inference; supercedes MKL_NUM_THREADS/OMP_NUM_THREADS")
    parser.add_argument("--language", type=str, default=default_app_config.language, choices=sorted(get_language_names()), \
                        help="language spoken in the audio, specify None to perform language detection")

    parser.add_argument('--auth_token', type=str, default=default_app_config.auth_token, help='HuggingFace API Token (pyannote-3.1 only)')
    parser.add_argument("--diarization", type=str2bool, default=default_app_config.diarization, \
                        help="whether to perform speaker diarization")
    parser.add_argument("--diarization_backend", type=str, default=default_app_config.diarization_backend, choices=DIARIZATION_BACKENDS, \
                        help="speaker diarization backend ('auto' selects pyannote-3.1 when HF token is set, else sherpa-onnx)")
    parser.add_argument("--diarization_num_speakers", type=int, default=default_app_config.diarization_speakers, help="Number of speakers")
    parser.add_argument("--diarization_min_speakers", type=int, default=default_app_config.diarization_min_speakers, help="Minimum number of speakers")
    parser.add_argument("--diarization_max_speakers", type=int, default=default_app_config.diarization_max_speakers, help="Maximum number of speakers")
    parser.add_argument("--diarization_process_timeout", type=int, default=default_app_config.diarization_process_timeout, \
                        help="Number of seconds before inactivate diarization processes are terminated. Use 0 to close processes immediately, or None for no timeout.")
    parser.add_argument("--include_speaker_in_subtitles", type=str2bool, default=default_app_config.include_speaker_in_subtitles, \
                        help="whether to prepend (SPEAKER_XX) labels into SRT/VTT subtitles")

    parser.add_argument("--llm_postprocess", type=str2bool, default=default_app_config.llm_postprocess, \
                        help="whether to proofread/translate transcript using a custom OpenAI-compatible LLM API")
    parser.add_argument("--llm_task", type=str, default=default_app_config.llm_task, choices=LLM_TASK_VALUES, \
                        help="LLM post-processing mode: proofread, translate, or bilingual")
    parser.add_argument("--llm_target_language", type=str, default=default_app_config.llm_target_language, \
                        help="target language when --llm_task is translate or bilingual")
    parser.add_argument("--llm_api_base_url", type=str, default=default_app_config.llm_api_base_url, \
                        help="OpenAI-compatible API base URL for LLM proofreading")
    parser.add_argument("--llm_api_key", type=str, default=None, \
                        help="API key for custom LLM API (defaults to WHISPER_WEBUI_LLM_API_KEY env, then config)")
    parser.add_argument("--llm_model", type=str, default=default_app_config.llm_model, \
                        help="model name for custom LLM proofreading API")
    parser.add_argument("--llm_prompt", type=str, default=default_app_config.llm_prompt, \
                        help="optional extra proofreading prompt / terminology instructions")
    parser.add_argument("--llm_timeout", type=float, default=default_app_config.llm_timeout, \
                        help="per-batch timeout in seconds for LLM post-processing (0 = unlimited)")
    parser.add_argument("--llm_batch_size", type=int, default=default_app_config.llm_batch_size, \
                        help="number of subtitle segments per LLM batch request")

    args = parser.parse_args().__dict__

    if args["api_key"] is None:
        args["api_key"] = os.environ.get("WHISPER_WEBUI_API_KEY", default_app_config.api_key)
    if args["llm_api_key"] is None:
        args["llm_api_key"] = os.environ.get("WHISPER_WEBUI_LLM_API_KEY", default_app_config.llm_api_key)

    updated_config = default_app_config.update(**args)

    if (threads := args.pop("threads")) > 0:
        torch.set_num_threads(threads)

    print("Using whisper implementation: " + updated_config.whisper_implementation)
    create_ui(app_config=updated_config)