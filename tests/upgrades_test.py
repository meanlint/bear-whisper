import os
import pickle
import sys
import tempfile
import unittest
import wave
from types import SimpleNamespace

import numpy as np
from starlette.datastructures import FormData

sys.path.append("../whisper-webui")

from src.audioCache import DecodedAudioCache
from src.config import ApplicationConfig, ModelConfig
from src.openaiApi import create_decode_options, parse_request
from src.segments import split_long_segments
from src.vad import (
    AbstractTranscription,
    NonSpeechStrategy,
    TranscriptionConfig,
    VadTenTranscription,
)
from src.vocalIsolation import isolated_audio_context
from src.whisper.abstractWhisperContainer import LambdaWhisperCallback
from src.whisper.fasterWhisperContainer import FasterWhisperCallback


def _write_wav(path: str, samples: np.ndarray, sample_rate: int = 16000):
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


class TestFasterWhisperUpgrades(unittest.TestCase):
    def test_callback_forwards_options_and_preserves_no_speech_prob(self):
        captured = {}

        class FakeModel:
            def transcribe(self, audio, **kwargs):
                captured.update(kwargs)
                seg = SimpleNamespace(
                    text=" hello",
                    start=0.0,
                    end=1.2,
                    no_speech_prob=0.85,
                    avg_logprob=-0.25,
                    compression_ratio=1.1,
                    words=[],
                )
                info = SimpleNamespace(language="en", language_probability=0.99, duration=1.2)
                return [seg], info

        container = SimpleNamespace(get_model=lambda: FakeModel())
        cb = FasterWhisperCallback(
            container,
            language="English",
            task="transcribe",
            hotwords="BearWhisper RoFormer",
            hallucination_silence_threshold=2.0,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        result = cb.invoke(np.zeros(16000, dtype=np.float32), 0, None, None)

        self.assertEqual(captured["hotwords"], "BearWhisper RoFormer")
        self.assertEqual(captured["hallucination_silence_threshold"], 2.0)
        self.assertEqual(captured["repetition_penalty"], 1.15)
        self.assertEqual(captured["no_repeat_ngram_size"], 3)
        self.assertAlmostEqual(result["segments"][0]["no_speech_prob"], 0.85)
        self.assertAlmostEqual(result["segments"][0]["avg_logprob"], -0.25)
        self.assertAlmostEqual(result["segments"][0]["compression_ratio"], 1.1)

    def test_prompt_window_filters_high_no_speech_prob(self):
        prompts_seen = []

        class StubVad(AbstractTranscription):
            def get_audio_segment(self, audio, start_time=None, duration=None):
                return np.zeros(16000, dtype=np.float32)

            def get_transcribe_timestamps(self, audio, config, start_time, end_time):
                return [{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}, {"start": 8.0, "end": 12.0}]

            def get_audio_duration(self, audio, config):
                return 12.0

        def fake_whisper(segment, idx, prompt, lang, listener):
            prompts_seen.append(prompt)
            if idx == 0:
                return {
                    "text": "Good speech.",
                    "segments": [{"start": 0.0, "end": 4.0, "text": "Good speech.", "no_speech_prob": 0.02}],
                    "language": "en",
                }
            elif idx == 1:
                return {
                    "text": "Thanks for watching!",
                    "segments": [{"start": 0.0, "end": 4.0, "text": "Thanks for watching!", "no_speech_prob": 0.85}],
                    "language": "en",
                }
            return {
                "text": "Next real sentence.",
                "segments": [{"start": 0.0, "end": 4.0, "text": "Next real sentence.", "no_speech_prob": 0.01}],
                "language": "en",
            }

        cfg = TranscriptionConfig(
            non_speech_strategy=NonSpeechStrategy.SKIP,
            max_silent_period=0.1,
            max_merge_size=5.0,
            segment_padding_left=0.0,
            segment_padding_right=0.0,
            max_prompt_window=10.0,
        )
        StubVad().transcribe("stub", LambdaWhisperCallback(fake_whisper), cfg)

        # Segment 1 sees Good speech; Segment 2 must NOT see the hallucinated segment 1 (no_speech_prob=0.85)
        self.assertIsNone(prompts_seen[0])
        self.assertEqual(prompts_seen[1], "Good speech.")
        self.assertEqual(prompts_seen[2], "Good speech.")


class TestAudioCacheAndSegmentSplitting(unittest.TestCase):
    def test_decoded_audio_cache_slice_and_pickle(self):
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        signal = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            _write_wav(wav_path, signal, sr)
            with DecodedAudioCache.from_file(wav_path, sample_rate=sr) as cache:
                pcm_path = cache.pcm_path
                self.assertAlmostEqual(cache.duration, 2.0, places=2)

                # Test pickling across spawn workers
                restored = pickle.loads(pickle.dumps(cache))
                sliced = restored.slice("0.5", "0.5")
                self.assertEqual(len(sliced), 8000)
                self.assertAlmostEqual(float(np.max(np.abs(sliced - signal[8000:16000]))), 0.0, places=3)
                restored.close()
            self.assertFalse(os.path.exists(pcm_path))
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    def test_split_long_segments_finds_energy_valley(self):
        sr = 16000
        total_sec = 46
        t = np.linspace(0, total_sec, sr * total_sec, endpoint=False, dtype=np.float32)
        audio = (0.4 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        # Inject a 0.3s quiet breath valley centered at 22.4s (within search window around 23.0s)
        audio[int(22.25 * sr):int(22.55 * sr)] = 0.001

        slicer = lambda s, d: audio[int(s * sr):int((s + d) * sr)]
        pieces = split_long_segments(
            [{"start": 0.0, "end": 46.0}],
            max_segment_size=28.0,
            audio_slicer=slicer,
            sample_rate=sr,
            search_window=4.0,
        )

        self.assertEqual(len(pieces), 2)
        self.assertLessEqual(pieces[0]["end"] - pieces[0]["start"], 28.0)
        self.assertLessEqual(pieces[1]["end"] - pieces[1]["start"], 28.0)
        # Cut point should land cleanly inside the quiet valley [22.25, 22.55]
        self.assertGreaterEqual(pieces[0]["end"], 22.20)
        self.assertLessEqual(pieces[0]["end"], 22.60)
        self.assertAlmostEqual(pieces[0]["end"], pieces[1]["start"])


class TestTenVadAndVocalIsolation(unittest.TestCase):
    def test_ten_vad_detects_speech_and_pickles(self):
        sr = 16000
        t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
        tone = (0.35 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        wav = np.concatenate([
            np.zeros(sr, dtype=np.float32),
            tone,
            np.zeros(sr, dtype=np.float32),
        ])

        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            _write_wav(wav_path, wav, sr)
            vad = VadTenTranscription()
            # Ensure picklable for multiprocessing ParallelTranscription
            vad = pickle.loads(pickle.dumps(vad))
            cfg = TranscriptionConfig(max_merge_size=30, segment_padding_left=1, segment_padding_right=1)
            with DecodedAudioCache.from_file(wav_path, sample_rate=sr) as cache:
                ts = vad.get_transcribe_timestamps(cache, cfg, 0.0, cache.duration)
            self.assertGreaterEqual(len(ts), 1)
            self.assertGreaterEqual(ts[0]["start"], 0.7)
            self.assertLessEqual(ts[0]["end"], 2.5)
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    def test_vocal_isolation_none_passthrough_and_validation(self):
        with isolated_audio_context("/tmp/example.wav", "none") as out:
            self.assertEqual(out, "/tmp/example.wav")
        with self.assertRaises(ValueError):
            with isolated_audio_context("/tmp/example.wav", "unknown-model"):
                pass

    def test_openai_api_parses_new_options(self):
        cfg = ApplicationConfig([ModelConfig("large-v3", "large-v3")], default_model_name="large-v3")
        req = parse_request(
            FormData([
                ("vad", "ten-vad"),
                ("vocal_isolation", "mel-band-roformer"),
                ("hotwords", "TEN-VAD RoFormer"),
                ("hallucination_silence_threshold", "1.5"),
                ("repetition_penalty", "1.1"),
                ("no_repeat_ngram_size", "3"),
            ]),
            cfg,
        )
        self.assertEqual(req.options["vad"], "ten-vad")
        self.assertEqual(req.options["vocal_isolation"], "mel-band-roformer")
        decode = create_decode_options(req.options)
        self.assertEqual(decode["hotwords"], "TEN-VAD RoFormer")
        self.assertEqual(decode["hallucination_silence_threshold"], 1.5)
        self.assertEqual(decode["repetition_penalty"], 1.1)
        self.assertEqual(decode["no_repeat_ngram_size"], 3)


class TestAlignmentDiarizationParakeetLLM(unittest.TestCase):
    def test_multilingual_alignment_tokenization_and_romanization(self):
        from src.alignment import romanize_tokens_for_mms, tokenize_for_alignment
        import torchaudio

        tokens = tokenize_for_alignment("你好，world! 2026")
        self.assertEqual(tokens, ["你", "好，", "world!", "2026"])

        valid_chars = set(torchaudio.pipelines.MMS_FA.get_dict().keys())
        mms_tokens, orig_indices = romanize_tokens_for_mms(tokens, valid_chars)
        self.assertEqual(len(mms_tokens), 4)
        self.assertEqual(orig_indices, [0, 1, 2, 3])
        self.assertEqual(mms_tokens[0], "ni")
        self.assertEqual(mms_tokens[1], "hao")
        self.assertEqual(mms_tokens[2], "world")
        self.assertEqual(mms_tokens[3], "*")

    def test_diarization_word_level_turn_splitting_and_backends(self):
        from unittest.mock import patch
        from src.diarization.diarization import (
            DEFAULT_DIARIZATION_BACKEND,
            Diarization,
            DiarizationEntry,
            resolve_diarization_backend,
        )

        self.assertEqual(DEFAULT_DIARIZATION_BACKEND, "auto")

        # Explicit sherpa-onnx backend works with zero HF token
        d = Diarization(backend="sherpa-onnx")
        self.assertEqual(d.backend, "sherpa-onnx")
        self.assertTrue(Diarization.has_libraries("sherpa-onnx"))

        # Test auto resolution and explicit pyannote-3.1 with isolated HF token state
        old_hk = os.environ.pop("HK_ACCESS_TOKEN", None)
        old_hf = os.environ.pop("HF_TOKEN", None)
        old_hub = os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)
        try:
            with patch("huggingface_hub.get_token", return_value=None):
                # auto without HF token -> sherpa-onnx
                self.assertEqual(resolve_diarization_backend("auto"), "sherpa-onnx")
                d_auto_no_tok = Diarization(backend="auto")
                self.assertEqual(d_auto_no_tok.backend, "sherpa-onnx")

                # explicit pyannote-3.1 without HF token -> ValueError
                with self.assertRaises(ValueError):
                    Diarization(backend="pyannote-3.1")

                # auto with explicit auth_token -> pyannote-3.1 (when pyannote.audio is installed)
                expected_with_tok = "pyannote-3.1" if Diarization.has_libraries("pyannote-3.1") else "sherpa-onnx"
                self.assertEqual(resolve_diarization_backend("auto", auth_token="dummy_token"), expected_with_tok)
                d_auto_tok = Diarization(backend="auto", auth_token="dummy_token")
                self.assertEqual(d_auto_tok.backend, expected_with_tok)

                # auto with HF_TOKEN env var -> pyannote-3.1
                with patch.dict(os.environ, {"HF_TOKEN": "dummy_env_token"}):
                    self.assertEqual(resolve_diarization_backend("auto"), expected_with_tok)
                    # explicit sherpa-onnx is still respected even when HF_TOKEN is present
                    self.assertEqual(resolve_diarization_backend("sherpa-onnx"), "sherpa-onnx")
        finally:
            if old_hk is not None:
                os.environ["HK_ACCESS_TOKEN"] = old_hk
            if old_hf is not None:
                os.environ["HF_TOKEN"] = old_hf
            if old_hub is not None:
                os.environ["HUGGINGFACE_HUB_TOKEN"] = old_hub

        # Word-level speaker turn splitting inside a single Whisper segment
        entries = [
            DiarizationEntry(0.0, 2.0, "SPEAKER_00"),
            DiarizationEntry(2.0, 4.0, "SPEAKER_01"),
        ]
        whisper_res = {
            "text": "Hello there Yes indeed",
            "segments": [
                {
                    "start": 0.1,
                    "end": 3.8,
                    "text": "Hello there Yes indeed",
                    "words": [
                        {"word": "Hello", "start": 0.1, "end": 0.9},
                        {"word": "there", "start": 1.0, "end": 1.8},
                        {"word": "Yes", "start": 2.1, "end": 2.8},
                        {"word": "indeed", "start": 2.9, "end": 3.8},
                    ],
                }
            ],
        }
        marked = d.mark_speakers(entries, whisper_res)
        self.assertEqual(len(marked["segments"]), 2)
        self.assertEqual(marked["segments"][0]["longest_speaker"], "SPEAKER_00")
        self.assertEqual(marked["segments"][0]["text"], "Hello there")
        self.assertEqual(marked["segments"][1]["longest_speaker"], "SPEAKER_01")
        self.assertEqual(marked["segments"][1]["text"], "Yes indeed")

        # Verify write_vtt + write_srt never duplicate "(SPEAKER_00)(SPEAKER_00)" and obey include_speaker=False
        from io import StringIO
        from src.utils import write_srt, write_vtt

        vtt_with, srt_with = StringIO(), StringIO()
        write_vtt(marked["segments"], vtt_with, maxLineWidth=80, include_speaker=True)
        write_srt(marked["segments"], srt_with, maxLineWidth=80, include_speaker=True)
        self.assertEqual(vtt_with.getvalue().count("(SPEAKER_00)"), 1)
        self.assertEqual(srt_with.getvalue().count("(SPEAKER_00)"), 1)
        self.assertNotIn("(SPEAKER_00) (SPEAKER_00)", srt_with.getvalue())

        vtt_clean, srt_clean = StringIO(), StringIO()
        write_vtt(marked["segments"], vtt_clean, maxLineWidth=80, include_speaker=False)
        write_srt(marked["segments"], srt_clean, maxLineWidth=80, include_speaker=False)
        self.assertNotIn("SPEAKER_", vtt_clean.getvalue())
        self.assertNotIn("SPEAKER_", srt_clean.getvalue())
        self.assertIn("Hello there", srt_clean.getvalue())
        self.assertIn("Yes indeed", srt_clean.getvalue())

    def test_parakeet_factory_routing_and_token_grouping(self):
        from src.whisper.parakeetContainer import ParakeetContainer, _tokens_to_words_and_segments
        from src.whisper.whisperFactory import create_whisper_container

        models = [
            ModelConfig("large-v3", "large-v3"),
            ModelConfig("parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2", type="parakeet"),
        ]
        container = create_whisper_container("faster-whisper", "parakeet-tdt-0.6b-v2", models=models)
        self.assertIsInstance(container, ParakeetContainer)

        segs = _tokens_to_words_and_segments(
            tokens=["▁Hello", "▁wor", "ld.", "▁How", "▁are", "▁you?"],
            timestamps=[0.1, 0.4, 0.6, 1.8, 2.0, 2.3],
            durations=[0.25, 0.18, 0.25, 0.2, 0.2, 0.3],
            audio_duration=3.0,
            full_text="Hello world. How are you?",
        )
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["text"], "Hello world.")
        self.assertEqual([w["word"] for w in segs[0]["words"]], ["Hello", "world."])
        self.assertEqual(segs[1]["text"], "How are you?")

        # Verify write_srt properly spaces Parakeet/MMS-FA words that lack leading spaces
        from io import StringIO
        from src.utils import write_srt
        buf = StringIO()
        write_srt(segs, buf, maxLineWidth=80)
        self.assertIn("Hello world.", buf.getvalue())
        self.assertIn("How are you?", buf.getvalue())

    def test_llm_postprocess_custom_api_preserves_timestamps_and_speakers(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from src.llmPostProcess import normalize_chat_completions_url, postprocess_result_with_llm

        self.assertEqual(normalize_chat_completions_url("https://api.deepseek.com"), "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(normalize_chat_completions_url("http://127.0.0.1:11434/v1/"), "http://127.0.0.1:11434/v1/chat/completions")

        received = {}

        class MockHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                received["path"] = self.path
                received["auth"] = self.headers.get("Authorization")
                received["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                reply = {
                    "choices": [
                        {
                            "message": {
                                "content": "```json\n"
                                + json.dumps([
                                    {"id": 0, "text": "大家好，欢迎使用 Whisper WebUI。"},
                                    {"id": 1, "text": "支持 NVIDIA Parakeet 和 TEN-VAD。"},
                                ], ensure_ascii=False)
                                + "\n```"
                            }
                        }
                    ]
                }
                data = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            orig = {
                "text": "大家好欢迎使用微斯帕 支持英伟达帕拉基特",
                "segments": [
                    {"start": 0.5, "end": 2.3, "text": "大家好欢迎使用微斯帕", "longest_speaker": "SPEAKER_00"},
                    {"start": 2.5, "end": 4.9, "text": "支持英伟达帕拉基特", "longest_speaker": "SPEAKER_01"},
                ],
                "language": "zh",
            }
            out = postprocess_result_with_llm(
                orig,
                enabled=True,
                api_base_url=f"http://127.0.0.1:{port}/v1",
                api_key="sk-custom-test",
                model="deepseek-chat",
                custom_prompt="专有名词：Whisper WebUI, NVIDIA Parakeet, TEN-VAD",
            )
            self.assertEqual(received["path"], "/v1/chat/completions")
            self.assertEqual(received["auth"], "Bearer sk-custom-test")
            self.assertEqual(received["body"]["model"], "deepseek-chat")
            self.assertEqual(out["segments"][0]["text"], "大家好，欢迎使用 Whisper WebUI。")
            self.assertEqual(out["segments"][0]["start"], 0.5)
            self.assertEqual(out["segments"][0]["end"], 2.3)
            self.assertEqual(out["segments"][0]["longest_speaker"], "SPEAKER_00")
            self.assertEqual(out["segments"][1]["text"], "支持 NVIDIA Parakeet 和 TEN-VAD。")
            self.assertEqual(out["segments"][1]["longest_speaker"], "SPEAKER_01")
        finally:
            server.shutdown()
            server.server_close()

    def test_llm_translate_and_bilingual_subtitles_preserve_newlines_and_timestamps(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from io import StringIO
        from src.llmPostProcess import postprocess_result_with_llm
        from src.utils import write_srt

        mode_holder = {"mode": "translate"}

        class MockTranslateHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if mode_holder["mode"] == "translate":
                    content = json.dumps([{"id": 0, "text": "你好，欢迎观看本期视频。"}], ensure_ascii=False)
                else:
                    content = json.dumps([
                        {"id": 0, "translation": "你好，欢迎观看本期视频。", "original": "Hello, welcome to this video."}
                    ], ensure_ascii=False)
                data = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), MockTranslateHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            orig = {
                "text": "Hello welcome to this video",
                "segments": [
                    {"start": 1.0, "end": 3.5, "text": "Hello welcome to this video", "words": [{"word": "Hello", "start": 1.0, "end": 1.5}]}
                ],
                "language": "en",
            }
            trans_out = postprocess_result_with_llm(
                orig, enabled=True, api_base_url=f"http://127.0.0.1:{port}/v1",
                model="deepseek-chat", task="translate", target_language="简体中文",
            )
            self.assertEqual(trans_out["segments"][0]["text"], "你好，欢迎观看本期视频。")
            self.assertEqual(trans_out["language"], "zh")
            self.assertNotIn("words", trans_out["segments"][0])

            mode_holder["mode"] = "bilingual"
            bi_out = postprocess_result_with_llm(
                orig, enabled=True, api_base_url=f"http://127.0.0.1:{port}/v1",
                model="deepseek-chat", task="bilingual", target_language="简体中文",
            )
            self.assertEqual(bi_out["segments"][0]["text"], "你好，欢迎观看本期视频。\nHello, welcome to this video.")
            buf = StringIO()
            write_srt(bi_out["segments"], buf, maxLineWidth=40, include_speaker=False)
            self.assertIn("你好，欢迎观看本期视频。\nHello, welcome to this video.", buf.getvalue())
        finally:
            server.shutdown()
            server.server_close()

    def test_openai_api_accepts_step456_options(self):
        from src.openaiApi import OpenAiApi

        cfg = ApplicationConfig(
            [ModelConfig("large-v3", "large-v3"), ModelConfig("parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2", type="parakeet")],
            default_model_name="large-v3",
        )
        req = parse_request(
            FormData([
                ("model", "parakeet-tdt-0.6b-v2"),
                ("alignment", "mms-fa"),
                ("diarization", "true"),
                ("diarization_backend", "sherpa-onnx"),
                ("llm_postprocess", "true"),
                ("llm_api_base_url", "http://127.0.0.1:11434/v1"),
                ("llm_model", "qwen2.5:7b"),
            ]),
            cfg,
        )
        self.assertEqual(req.model, "parakeet-tdt-0.6b-v2")
        self.assertEqual(req.options["alignment"], "mms-fa")
        self.assertEqual(req.options["diarization_backend"], "sherpa-onnx")
        self.assertTrue(req.options["llm_postprocess"])
        # Must NOT require HF token when using sherpa-onnx diarization backend
        OpenAiApi(None, cfg).check_diarization(req)

    def test_qwen3_asr_routing_language_context_and_splitting(self):
        from src.whisper.qwen3AsrContainer import (
            Qwen3AsrCallback,
            Qwen3AsrContainer,
            normalize_qwen_language,
            qwen_language_to_code,
            split_text_to_timed_segments,
        )
        from src.whisper.whisperFactory import create_whisper_container

        models = [
            ModelConfig("large-v3", "large-v3"),
            ModelConfig("qwen3-asr-0.6b", "Qwen/Qwen3-ASR-0.6B", type="qwen3-asr"),
            ModelConfig("qwen3-asr-1.7b", "Qwen/Qwen3-ASR-1.7B", type="qwen3-asr"),
        ]
        container = create_whisper_container("faster-whisper", "qwen3-asr-1.7b", models=models)
        self.assertIsInstance(container, Qwen3AsrContainer)
        self.assertEqual(container._resolve_model_id(), "Qwen/Qwen3-ASR-1.7B")

        self.assertEqual(normalize_qwen_language("chinese"), "Chinese")
        self.assertEqual(normalize_qwen_language("zh"), "Chinese")
        self.assertEqual(normalize_qwen_language("cantonese"), "Cantonese")
        self.assertEqual(normalize_qwen_language("ja"), "Japanese")
        self.assertIsNone(normalize_qwen_language("nonexistent-lang"))

        self.assertEqual(qwen_language_to_code("Chinese,English"), "zh")
        self.assertEqual(qwen_language_to_code("Cantonese"), "zh")
        self.assertEqual(qwen_language_to_code("Japanese"), "ja")

        # Multi-sentence CJK splitting
        segs = split_text_to_timed_segments("你好世界。今天天气真好！", duration=4.0)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["text"], "你好世界。")
        self.assertEqual(segs[1]["text"], "今天天气真好！")
        self.assertAlmostEqual(segs[0]["start"], 0.0)
        self.assertAlmostEqual(segs[1]["end"], 4.0)

        # Callback context + hotwords + language forwarding
        captured = {}

        class FakeQwenModel:
            def transcribe(self, audio, context="", language=None, return_time_stamps=False):
                captured["sr"] = audio[1]
                captured["context"] = context
                captured["language"] = language
                return [SimpleNamespace(language="Chinese", text="欢迎使用 Qwen3-ASR。")]

        cb = Qwen3AsrCallback(
            SimpleNamespace(get_model=lambda: FakeQwenModel()),
            language="chinese",
            task="transcribe",
            hotwords="Qwen3-ASR TEN-VAD",
        )
        res = cb.invoke(np.zeros(16000, dtype=np.float32), 0, "上文提示", None)
        self.assertEqual(captured["sr"], 16000)
        self.assertEqual(captured["language"], "Chinese")
        self.assertIn("Qwen3-ASR TEN-VAD", captured["context"])
        self.assertIn("上文提示", captured["context"])
        self.assertEqual(res["language"], "zh")
        self.assertEqual(res["segments"][0]["text"], "欢迎使用 Qwen3-ASR。")

        # Verify global HuggingFace is the default download source, while ModelScope remains selectable
        from unittest.mock import patch
        from src.whisper.qwen3AsrContainer import download_qwen3_model

        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(download_qwen3_model(tmpdir), tmpdir)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("QWEN3_ASR_SOURCE", None)
                with patch("huggingface_hub.snapshot_download", return_value=tmpdir) as mock_hf:
                    out_dir = download_qwen3_model("Qwen/Qwen3-ASR-1.7B", cache_dir=tmpdir)
                    self.assertEqual(out_dir, tmpdir)
                    mock_hf.assert_called_once_with(repo_id="Qwen/Qwen3-ASR-1.7B", cache_dir=tmpdir)
            with patch("modelscope.snapshot_download", return_value=tmpdir) as mock_ms:
                out_dir = download_qwen3_model("Qwen/Qwen3-ASR-1.7B", cache_dir=tmpdir, source="modelscope")
                self.assertEqual(out_dir, tmpdir)
                mock_ms.assert_called_once_with("Qwen/Qwen3-ASR-1.7B", cache_dir=tmpdir)

    def test_chinese_webui_presets_valid_against_config(self):
        from src.config import VAD_CHOICES
        from src.alignment import ALIGNMENT_VALUES
        from src.diarization.diarization import DIARIZATION_BACKENDS
        from src.presets import BUILTIN_PRESETS, DEFAULT_PRESET_NAME, get_preset_names, resolve_preset_values
        from src.vocalIsolation import VOCAL_ISOLATION_VALUES

        cfg = ApplicationConfig.create_default()
        available_models = cfg.get_model_names()
        names = get_preset_names()
        self.assertEqual(names[0], DEFAULT_PRESET_NAME)
        self.assertEqual(len(BUILTIN_PRESETS), 12)

        for name in names:
            desc, vals = resolve_preset_values(name, cfg, available_models)
            self.assertTrue(len(desc) > 0)
            self.assertIn(vals["model"], available_models)
            self.assertIn(vals["vad"], VAD_CHOICES)
            self.assertIn(vals["vocal_isolation"], VOCAL_ISOLATION_VALUES)
            self.assertIn(vals["alignment"], ALIGNMENT_VALUES)
            self.assertIn(vals["diarization_backend"], DIARIZATION_BACKENDS)
            self.assertIn(vals["task"], ("transcribe", "translate"))

    def test_custom_presets_save_copy_from_builtin_and_delete(self):
        from src.presets import (
            BUILTIN_PRESETS,
            copy_preset_as_custom,
            delete_custom_preset,
            get_preset_names,
            resolve_preset_values,
            save_custom_preset,
        )

        cfg = ApplicationConfig.create_default()
        models = cfg.get_model_names()
        fd, tmp_presets = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.remove(tmp_presets)
        try:
            # 1. Copy directly from a built-in preset with auto-generated name
            src_builtin = BUILTIN_PRESETS[5].name  # Parakeet English preset
            copied = copy_preset_as_custom(src_builtin, "", cfg, available_models=models, presets_path=tmp_presets)
            self.assertTrue(copied.name.startswith("[自定义] "))
            self.assertIn("副本", copied.name)
            self.assertEqual(copied.values["model"], "parakeet-tdt-0.6b-v2")
            self.assertIn(copied.name, get_preset_names(presets_path=tmp_presets))

            # 2. Save custom preset (and verify secret keys like llm_api_key are stripped!)
            saved = save_custom_preset(
                "我的英剧双语",
                {
                    "model": "parakeet-tdt-0.6b-v2",
                    "vad": "ten-vad-skip-gaps",
                    "llm_postprocess": True,
                    "llm_task": "bilingual",
                    "llm_target_language": "简体中文",
                    "llm_api_key": "sk-must-not-be-saved",
                },
                description="英剧双语字幕",
                presets_path=tmp_presets,
            )
            self.assertEqual(saved.name, "[自定义] 我的英剧双语")
            self.assertNotIn("llm_api_key", saved.values)

            desc, resolved = resolve_preset_values(saved.name, cfg, available_models=models, presets_path=tmp_presets)
            self.assertIn("自定义预设", desc)
            self.assertEqual(resolved["llm_task"], "bilingual")
            self.assertEqual(resolved["model"], "parakeet-tdt-0.6b-v2")

            # 3. Built-in presets cannot be overwritten or deleted
            with self.assertRaises(ValueError):
                save_custom_preset(src_builtin, {"model": "base"}, presets_path=tmp_presets)
            with self.assertRaises(ValueError):
                delete_custom_preset(src_builtin, presets_path=tmp_presets)

            # 4. Delete custom preset cleanly
            self.assertTrue(delete_custom_preset(saved.name, presets_path=tmp_presets))
            self.assertNotIn(saved.name, get_preset_names(presets_path=tmp_presets))
        finally:
            if os.path.exists(tmp_presets):
                os.remove(tmp_presets)

    def test_llm_env_vars_override_config_json5_defaults(self):
        from unittest.mock import patch

        with patch.dict(
            os.environ,
            {
                "WHISPER_WEBUI_LLM_BASE_URL": "https://api.deepseek.com/v1",
                "WHISPER_WEBUI_LLM_API_KEY": "sk-env-key",
                "WHISPER_WEBUI_LLM_MODEL": "deepseek-chat",
                "WHISPER_WEBUI_LLM_TIMEOUT": "600",
                "WHISPER_WEBUI_LLM_BATCH_SIZE": "15",
            },
        ):
            cfg = ApplicationConfig.create_default()
            self.assertEqual(cfg.llm_api_base_url, "https://api.deepseek.com/v1")
            self.assertEqual(cfg.llm_api_key, "sk-env-key")
            self.assertEqual(cfg.llm_model, "deepseek-chat")
            self.assertEqual(cfg.llm_timeout, 600.0)
            self.assertEqual(cfg.llm_batch_size, 15)

    def test_llm_sse_streaming_and_timeout_circuit_breaker(self):
        import json
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from src.llmPostProcess import postprocess_result_with_llm

        calls = {"sse": 0, "slow": 0}

        class MockStreamAndTimeoutHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/sse/v1/chat/completions":
                    calls["sse"] += 1
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.end_headers()
                    chunks = [
                        {"choices": [{"delta": {"reasoning_content": "thinking..."}}]},
                        {"choices": [{"delta": {"content": '[{"id": 0, "text": "'}}]},
                        {"choices": [{"delta": {"content": '流式翻译成功。"}]'}}]},
                    ]
                    for ch in chunks:
                        self.wfile.write(("data: " + json.dumps(ch, ensure_ascii=False) + "\n\n").encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    calls["slow"] += 1
                    # Simulate a stalled API that exceeds client timeout
                    time.sleep(1.5)
                    try:
                        self.send_response(200)
                        self.end_headers()
                    except Exception:
                        pass

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockStreamAndTimeoutHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. SSE streaming ignores reasoning_content and parses JSON chunks cleanly
            progress_events = []
            sse_res = postprocess_result_with_llm(
                {
                    "text": "hello",
                    "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
                    "language": "en",
                },
                enabled=True,
                api_base_url=f"http://127.0.0.1:{port}/sse/v1",
                model="thinking-model",
                task="translate",
                target_language="简体中文",
                timeout=10.0,
                progress_callback=lambda r, d: progress_events.append((r, d)),
            )
            self.assertEqual(sse_res["segments"][0]["text"], "流式翻译成功。")
            self.assertEqual(calls["sse"], 1)
            self.assertTrue(len(progress_events) >= 2)

            # 2. Circuit breaker aborts after max_consecutive_failures=2 instead of hanging through all 5 batches
            many_segs = [{"start": float(i), "end": float(i + 1), "text": f"seg {i}"} for i in range(5)]
            t0 = time.monotonic()
            out_timeout = postprocess_result_with_llm(
                {"text": "orig", "segments": many_segs, "language": "en"},
                enabled=True,
                api_base_url=f"http://127.0.0.1:{port}/slow/v1",
                model="slow-model",
                task="proofread",
                batch_size=1,
                timeout=0.35,
                max_consecutive_failures=2,
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(calls["slow"], 2)
            self.assertLess(elapsed, 2.5)
            # Original text preserved for all segments
            self.assertEqual([s["text"] for s in out_timeout["segments"]], [f"seg {i}" for i in range(5)])
        finally:
            server.shutdown()
            server.server_close()

    def test_llm_think_tags_truncated_salvage_and_split_retry(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from src.llmPostProcess import _extract_json_updates, postprocess_result_with_llm

        # 1. <think> block containing misleading [brackets] must not break JSON parsing
        reply_with_think = (
            "<think>Checking segments [0..1] carefully, note [important].</think>\n"
            '```json\n[{"id": 0, "text": "第一句"}, {"id": 1, "text": "第二句",}]\n```'
        )
        updates = _extract_json_updates(reply_with_think, task="translate")
        self.assertEqual(updates, {0: "第一句", 1: "第二句"})

        # 2. Truncated JSON array still salvages complete objects
        truncated = '[{"id": 0, "text": "句子零"}, {"id": 1, "text": "句子一"}, {"id": 2, "text": "未完'
        salvaged = _extract_json_updates(truncated, task="translate")
        self.assertEqual(salvaged, {0: "句子零", 1: "句子一"})

        # 3. End-to-end: large batch fails JSON parse -> splits into 2 halves and translates all 6 segments
        request_sizes = []

        class SplitMockHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = body["messages"][1]["content"]
                payload = json.loads(user_msg.split("\n", 1)[1])
                segs = payload["segments"]
                request_sizes.append(len(segs))

                if len(segs) >= 6:
                    # Simulate garbled/unparseable output for a large batch
                    content = "Sorry, malformed output without valid json"
                else:
                    content = json.dumps(
                        [{"id": s["id"], "text": f"译文{s['id']}"} for s in segs],
                        ensure_ascii=False,
                    )

                data = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), SplitMockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            segs = [{"start": float(i), "end": float(i + 1), "text": f"Line {i}"} for i in range(6)]
            out = postprocess_result_with_llm(
                {"text": "orig", "segments": segs, "language": "en"},
                enabled=True,
                api_base_url=f"http://127.0.0.1:{port}/v1",
                model="test-model",
                task="translate",
                target_language="简体中文",
                batch_size=6,
                timeout=10.0,
            )
            self.assertEqual(request_sizes, [6, 3, 3])
            self.assertEqual([s["text"] for s in out["segments"]], [f"译文{i}" for i in range(6)])
        finally:
            server.shutdown()
            server.server_close()

    def test_llm_full_subtitle_oneshot_drop_hallucinations_and_rolling_history(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from src.llmPostProcess import postprocess_result_with_llm

        captured_payloads = []

        class CleanupAndHistoryHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = body["messages"][1]["content"]
                payload = json.loads(user_msg.split("\n", 1)[1])
                captured_payloads.append(payload)

                segs = payload["segments"]
                out_items = []
                for s in segs:
                    sid = s["id"]
                    txt = s["text"]
                    # Drop repeated hallucinated segments via "" or drop=True
                    if "HALLUCINATION" in txt:
                        out_items.append({"id": sid, "text": ""})
                    elif "SPAM" in txt:
                        out_items.append({"id": sid, "drop": True})
                    else:
                        out_items.append({"id": sid, "text": f"中文-{sid}"})

                data = json.dumps({"choices": [{"message": {"content": json.dumps(out_items, ensure_ascii=False)}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), CleanupAndHistoryHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            orig_segs = [
                {"start": 0.0, "end": 1.5, "text": "Hello"},
                {"start": 2.0, "end": 19.0, "text": "HALLUCINATION repeat"},
                {"start": 20.0, "end": 22.0, "text": "World"},
                {"start": 23.0, "end": 35.0, "text": "SPAM uh"},
                {"start": 36.0, "end": 38.0, "text": "Goodbye"},
            ]

            # 1. Full-subtitle one-shot mode (batch_size=0): sends all 5 segments with timestamps in 1 call, drops 2 hallucinations
            out_full = postprocess_result_with_llm(
                {"text": "orig", "segments": orig_segs, "language": "en"},
                enabled=True,
                api_base_url=f"http://127.0.0.1:{port}/v1",
                model="test-model",
                task="translate",
                target_language="简体中文",
                batch_size=0,
                timeout=10.0,
            )
            self.assertEqual(len(captured_payloads), 1)
            self.assertEqual(len(captured_payloads[0]["segments"]), 5)
            self.assertIn("start", captured_payloads[0]["segments"][0])
            self.assertIn("end", captured_payloads[0]["segments"][0])
            self.assertEqual([s["text"] for s in out_full["segments"]], ["中文-0", "中文-2", "中文-4"])

            # 2. Batched mode (batch_size=2): batch 2 & 3 receive ALL previously processed non-dropped segments as rolling history
            captured_payloads.clear()
            out_batched = postprocess_result_with_llm(
                {"text": "orig", "segments": orig_segs, "language": "en"},
                enabled=True,
                api_base_url=f"http://127.0.0.1:{port}/v1",
                model="test-model",
                task="translate",
                target_language="简体中文",
                batch_size=2,
                timeout=10.0,
            )
            self.assertEqual(len(captured_payloads), 3)
            self.assertNotIn("previously_processed_readonly", captured_payloads[0])
            # Batch 2 sees processed segment 0 ("中文-0"), NOT dropped segment 1
            self.assertEqual([h["text"] for h in captured_payloads[1]["previously_processed_readonly"]], ["中文-0"])
            # Batch 3 sees ALL previously processed segments (0 and 2), NOT dropped 1 & 3
            self.assertEqual([h["text"] for h in captured_payloads[2]["previously_processed_readonly"]], ["中文-0", "中文-2"])
            self.assertEqual([s["text"] for s in out_batched["segments"]], ["中文-0", "中文-2", "中文-4"])
        finally:
            server.shutdown()
            server.server_close()

    def test_hardware_detection_recommendations_and_local_config_overlay(self):
        from unittest.mock import patch
        from src.hardware import GpuDeviceInfo, HardwareProfile, recommend_config, write_local_config

        # 1. Generic 6-core CPU + 16 GB AMD RDNA3 GPU on Linux ROCm
        amd_linux = HardwareProfile(
            os_name="linux",
            arch="x86_64",
            cpu_model="Generic 6-Core CPU",
            logical_cores=12,
            physical_cores=6,
            ram_gb=32.0,
            gpus=[GpuDeviceInfo(vendor="amd", name="Generic AMD RDNA3 GPU", vram_gb=16.0, arch="gfx1101")],
            rocm_runtime_detected=True,
            has_hf_token=False,
        )
        amd_rec = recommend_config(amd_linux)
        self.assertEqual(amd_rec["uv_extra"], "rocm62")
        self.assertEqual(amd_rec["accelerator"], "amd-rocm")
        self.assertEqual(amd_rec["config_overrides"]["whisper_implementation"], "whisper")
        self.assertEqual(amd_rec["config_overrides"]["device"], "cuda")
        self.assertEqual(amd_rec["config_overrides"]["compute_type"], "float16")
        self.assertEqual(amd_rec["config_overrides"]["default_model_name"], "large-v3")
        self.assertEqual(amd_rec["config_overrides"]["vad_cpu_cores"], 6)
        self.assertEqual(amd_rec["config_overrides"]["vad_parallel_devices"], "0")
        self.assertEqual(amd_rec["config_overrides"]["diarization_backend"], "auto")
        self.assertEqual(amd_rec["env_hints"].get("HSA_OVERRIDE_GFX_VERSION"), "11.0.0")

        # 2. Generic 6-core CPU + AMD GPU on native Windows -> CPU fast mode + WSL2 hint
        amd_win = HardwareProfile(
            os_name="windows",
            arch="amd64",
            cpu_model="Generic 6-Core CPU",
            logical_cores=12,
            physical_cores=6,
            ram_gb=32.0,
            gpus=[GpuDeviceInfo(vendor="amd", name="Generic AMD RDNA3 GPU", vram_gb=16.0, arch="gfx1101")],
        )
        win_rec = recommend_config(amd_win)
        self.assertEqual(win_rec["uv_extra"], "cpu")
        self.assertEqual(win_rec["config_overrides"]["whisper_implementation"], "faster-whisper")
        self.assertEqual(win_rec["config_overrides"]["device"], "cpu")
        self.assertEqual(win_rec["config_overrides"]["compute_type"], "int8")
        self.assertEqual(win_rec["config_overrides"]["default_model_name"], "large-v3-turbo")
        self.assertEqual(win_rec["config_overrides"]["vad_parallel_devices"], "")
        self.assertTrue(any("WSL2" in n for n in win_rec["notes"]))

        # 3. Generic 6 GB NVIDIA GPU -> faster-whisper int8_float16; 24 GB GPU -> float16
        nv6 = HardwareProfile(
            os_name="linux", arch="x86_64", cpu_model="Generic Mobile CPU", logical_cores=12, physical_cores=6, ram_gb=16.0,
            gpus=[GpuDeviceInfo(vendor="nvidia", name="Generic NVIDIA 6GB GPU", vram_gb=6.0, arch="sm_89")],
            has_hf_token=True,
        )
        nv6_rec = recommend_config(nv6)
        self.assertEqual(nv6_rec["uv_extra"], "cu124")
        self.assertEqual(nv6_rec["config_overrides"]["compute_type"], "int8_float16")
        self.assertEqual(nv6_rec["config_overrides"]["diarization_backend"], "auto")

        nv24 = HardwareProfile(
            os_name="linux", arch="x86_64", cpu_model="i9", logical_cores=16, physical_cores=8, ram_gb=64.0,
            gpus=[GpuDeviceInfo(vendor="nvidia", name="Generic NVIDIA 24GB GPU", vram_gb=24.0, arch="sm_89")],
        )
        self.assertEqual(recommend_config(nv24)["config_overrides"]["compute_type"], "float16")

        # 4. config.local.json5 overlays config.json5 while .env still takes higher precedence
        with tempfile.TemporaryDirectory() as tmpdir:
            local_cfg = os.path.join(tmpdir, "config.local.json5")
            write_local_config(local_cfg, amd_rec, amd_linux)
            with patch.dict(
                os.environ,
                {
                    "WHISPER_WEBUI_LOCAL_CONFIG": local_cfg,
                    "WHISPER_WEBUI_LLM_MODEL": "env-override-model",
                },
            ):
                cfg = ApplicationConfig.create_default()
                self.assertEqual(cfg.whisper_implementation, "whisper")
                self.assertEqual(cfg.compute_type, "float16")
                self.assertEqual(cfg.vad_cpu_cores, 6)
                self.assertEqual(cfg.llm_model, "env-override-model")

    def test_bear_whisper_new_models_i18n_stats_and_gradio5_ui_build(self):
        from app import WhisperTranscriber
        from src.i18n import tr
        from src.ui import build_demo
        from src.whisper.parakeetContainer import PARAKEET_PRESETS, ParakeetContainer
        from src.whisper.senseVoiceContainer import SenseVoiceContainer, normalize_sensevoice_language
        from src.whisper.whisperFactory import create_whisper_container

        cfg = ApplicationConfig.create_default()
        names = cfg.get_model_names()
        for expected in (
            "distil-large-v3",
            "distil-large-v3.5",
            "kotoba-whisper-v2.0",
            "kotoba-whisper-bilingual-v1.0",
            "anime-whisper",
            "parakeet-tdt-0.6b-v3",
            "sensevoice-small",
            "medium.en",
        ):
            self.assertIn(expected, names)

        # Japanese CTranslate2 repos auto-route to FasterWhisperContainer even when global backend is 'whisper'
        from src.whisper.fasterWhisperContainer import FasterWhisperContainer
        self.assertIsInstance(create_whisper_container("whisper", "kotoba-whisper-v2.0", models=cfg.models), FasterWhisperContainer)
        self.assertIsInstance(create_whisper_container("whisper", "anime-whisper", models=cfg.models), FasterWhisperContainer)

        # Parakeet v3 and SenseVoice-Small routing
        self.assertIn("parakeet-tdt-0.6b-v3", PARAKEET_PRESETS)
        self.assertIsInstance(create_whisper_container("faster-whisper", "parakeet-tdt-0.6b-v3", models=cfg.models), ParakeetContainer)
        self.assertIsInstance(create_whisper_container("faster-whisper", "sensevoice-small", models=cfg.models), SenseVoiceContainer)
        self.assertEqual(normalize_sensevoice_language("Chinese"), "zh")
        self.assertEqual(normalize_sensevoice_language("Cantonese"), "yue")

        # Bilingual UI copy, localized English presets, 6 color themes & Bear Whisper 📊 branding
        from src.i18n import COLOR_THEMES, get_color_theme_choices
        from src.presets import BUILTIN_PRESETS, DEFAULT_PRESET_NAME, get_preset_choices, resolve_preset_values

        self.assertIn("Bear Whisper", tr("zh", "header_md", max_len_note=""))
        self.assertIn("📊", tr("zh", "header_md", max_len_note=""))
        self.assertIn("Bear Whisper", tr("en", "header_md", max_len_note=""))
        self.assertIn("Quick Transcribe", tr("en", "tab_simple"))

        en_preset_choices = get_preset_choices("English")
        self.assertEqual(len(en_preset_choices), len(BUILTIN_PRESETS) + 1)
        self.assertEqual(en_preset_choices[0][1], DEFAULT_PRESET_NAME)
        self.assertIn("Default", en_preset_choices[0][0])
        # Every built-in preset has an English label & description
        for label, canonical in en_preset_choices[1:]:
            self.assertNotEqual(label, canonical)
            desc_en, _ = resolve_preset_values(canonical, cfg, ui_lang="English")
            self.assertIn("Applied Built-in Preset", desc_en)

        self.assertEqual(len(COLOR_THEMES), 6)
        self.assertEqual(len(get_color_theme_choices("English")), 6)
        self.assertEqual(get_color_theme_choices("English")[0][1], "bear-amber")

        # Stats recording + full Gradio 5 Blocks UI construction check
        ui = WhisperTranscriber(app_config=cfg)
        ui.record_run_stats("transcribe", "large-v3", 60.0, 5.0, 20, 420, "zh")
        self.assertIn("12.0x", ui.format_last_stats_md("中文"))
        self.assertIn("12.0x", ui.format_last_stats_md("English"))
        self.assertIn("large-v3", ui.format_dashboard_md("English"))

        demo, _ = build_demo(ui, cfg)
        self.assertEqual(demo.title, "🐻 📊 Bear Whisper")


if __name__ == "__main__":
    unittest.main()
