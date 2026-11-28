import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import requests

LLM_TASK_VALUES = ["proofread", "translate", "bilingual"]

DEFAULT_LLM_TIMEOUT = 300.0
# 0 = send the entire subtitle in one request (recommended for modern long-context LLMs);
# >0 = process in batches of N segments, passing all previously processed segments as rolling history.
DEFAULT_LLM_BATCH_SIZE = 0
DEFAULT_LLM_MAX_CONSECUTIVE_FAILURES = 3
DEFAULT_HISTORY_MAX_SEGMENTS = 200
DEFAULT_HISTORY_MAX_CHARS = 24000
TRUNCATION_CONTINUATION_CHUNK_SIZE = 50

LLM_TARGET_LANGUAGES = [
    "简体中文",
    "繁体中文",
    "English",
    "日本語",
    "한국어",
    "Français",
    "Deutsch",
    "Español",
]

_ASR_CLEANUP_RULES = (
    "You also act as an expert ASR subtitle cleaner using full context and segment timestamps (`start`/`end` in seconds):\n"
    "1. Fix obvious ASR misrecognitions, homophones, garbled words, missing/broken punctuation, and awkward stutters from context.\n"
    "2. Remove clear ASR hallucinations and artifacts by setting text to an empty string `\"\"`:\n"
    "   - Consecutive repetition loops (e.g. the same sentence/phrase repeated abnormally across consecutive segments or over implausibly long pauses/breathing gaps);\n"
    "   - Phantom watermark/outro hallucinations unrelated to the dialogue (e.g. 'Thanks for watching', 'Please subscribe', 'Amara.org', random subtitle credits);\n"
    "   - Excessive repetitive meaningless filler/noise spam (e.g. many consecutive 'Uh', 'Mm', 'Oh' across long non-speech stretches — keep genuine conversational reactions, drop repetitive spam).\n"
    "3. Keep all genuine dialogue faithful — do NOT summarize or drop real spoken lines.\n"
    "4. If `previously_processed_readonly` is provided, use it to maintain consistent terminology, character tone, and narrative flow AND to detect cross-batch repetition loops, but output ONLY entries for the IDs in `segments`."
)

DEFAULT_LLM_PROOFREAD_PROMPT = (
    "You are an expert ASR transcript proofreader and subtitle cleaner.\n"
    + _ASR_CLEANUP_RULES
    + "\nKeep the original spoken language (do NOT translate).\n"
    "Return ONLY a JSON array of objects with exact keys `id` (int) and `text` (string; use `\"\"` to delete hallucinated/spam segments), matching every input id in `segments`."
)

DEFAULT_LLM_TRANSLATE_PROMPT = (
    "You are an expert subtitle cleaner and translator.\n"
    + _ASR_CLEANUP_RULES
    + "\nTranslate every valid subtitle segment into natural, idiomatic, concise {target_language} suitable for video subtitles, ensuring smooth phrasing across fragmented short lines and consistent terminology throughout.\n"
    "Return ONLY a JSON array of objects with exact keys `id` (int) and `text` (string in {target_language} only; use `\"\"` to delete hallucinated/spam segments), matching every input id in `segments`."
)

DEFAULT_LLM_BILINGUAL_PROMPT = (
    "You are an expert bilingual subtitle cleaner and translator.\n"
    + _ASR_CLEANUP_RULES
    + "\nFor each valid segment, output the cleaned original text (`original`) AND a natural, idiomatic, concise {target_language} translation (`translation`).\n"
    "Return ONLY a JSON array of objects with exact keys `id` (int), `translation` (string in {target_language}), and `original` (string in the original spoken language) — set both to `\"\"` to delete hallucinated/spam segments — matching every input id in `segments`."
)


class _HttpStatusError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def _is_fatal_llm_error(exc: Exception) -> bool:
    """
    Errors where retrying subsequent batches against the same endpoint is pointless
    (unreachable host, bad TLS, invalid URL, auth failure, invalid endpoint/model 404).
    """
    if isinstance(
        exc,
        (
            requests.exceptions.ConnectTimeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.SSLError,
            requests.exceptions.InvalidURL,
        ),
    ):
        return True
    if isinstance(exc, _HttpStatusError) and exc.status_code in (401, 403, 404):
        return True
    return False


def _is_timeout_error(exc: Exception) -> bool:
    return isinstance(exc, (TimeoutError, requests.exceptions.ReadTimeout, requests.exceptions.Timeout))


def _set_raw_socket_timeout(resp: requests.Response, seconds: float) -> None:
    """Best-effort update of the underlying socket timeout so a stalled SSE stream obeys total deadline."""
    try:
        raw = getattr(resp, "raw", None)
        fp = getattr(raw, "_fp", None)
        inner_fp = getattr(fp, "fp", None)
        raw_io = getattr(inner_fp, "raw", None)
        sock = getattr(raw_io, "_sock", None)
        if sock is not None and hasattr(sock, "settimeout"):
            sock.settimeout(max(0.5, float(seconds)))
    except Exception:
        pass


def _extract_text_from_content(content: Any) -> str:
    """Extract plain text from either string content or OpenAI/Gemini multimodal content-part lists."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return ""


def normalize_chat_completions_url(base_url: str) -> str:
    """
    Accepts any OpenAI-compatible base URL:
    - https://api.openai.com/v1          -> https://api.openai.com/v1/chat/completions
    - https://api.deepseek.com           -> https://api.deepseek.com/v1/chat/completions
    - http://127.0.0.1:11434/v1          -> http://127.0.0.1:11434/v1/chat/completions
    - https://host/custom/chat/completions -> unchanged
    """
    url = (base_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("llm_api_base_url is required when LLM post-processing is enabled.")
    if url.endswith("/chat/completions"):
        return url
    if re.search(r"/v\d+$", url):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def _strip_thinking_blocks(text: str) -> str:
    cleaned = re.sub(r"<(?:think|thought|reasoning)>[\s\S]*?</(?:think|thought|reasoning)>", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"^[\s\S]*?</(?:think|thought|reasoning)>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _items_to_updates(items: List[Any], task: str) -> Dict[int, str]:
    updates: Dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict) or "id" not in item:
            continue
        try:
            seg_id = int(item["id"])
        except (TypeError, ValueError):
            continue
        if item.get("drop") is True:
            updates[seg_id] = ""
            continue
        if task == "bilingual":
            raw_trans = item.get("translation") if "translation" in item else item.get("text")
            raw_orig = item.get("original")
            if raw_trans is None and raw_orig is None:
                continue
            trans = str(raw_trans or "").strip()
            orig = str(raw_orig or "").strip()
            if not trans and not orig:
                updates[seg_id] = ""
            elif trans and orig and trans != orig:
                updates[seg_id] = f"{trans}\n{orig}"
            elif trans:
                updates[seg_id] = trans
            else:
                updates[seg_id] = orig
        else:
            val = item.get("text") if "text" in item else item.get("translation")
            if val is not None:
                updates[seg_id] = str(val).strip()
    return updates


def _try_parse_json_candidate(candidate: str) -> Optional[List[Any]]:
    for text in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            for key in ("segments", "items", "results", "data"):
                if isinstance(parsed.get(key), list):
                    return parsed[key]
        if isinstance(parsed, list):
            return parsed
    return None


def _salvage_json_objects(text: str) -> List[Dict[str, Any]]:
    """
    Scan text with JSONDecoder.raw_decode to recover either complete JSON arrays
    or individual `{"id": ..., "text": ...}` objects when the outer array was truncated
    or surrounded by prose / thinking text.
    """
    decoder = json.JSONDecoder()
    best_list: List[Any] = []
    individual_objs: List[Dict[str, Any]] = []

    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in "[{":
            try:
                obj, end = decoder.raw_decode(text, idx)
                if isinstance(obj, list) and len(obj) > len(best_list):
                    if any(isinstance(x, dict) and "id" in x for x in obj):
                        best_list = obj
                        idx = end
                        continue
                elif isinstance(obj, dict):
                    wrapped_list = None
                    for key in ("segments", "items", "results", "data"):
                        if isinstance(obj.get(key), list):
                            wrapped_list = obj[key]
                            break
                    if wrapped_list is not None and len(wrapped_list) > len(best_list):
                        best_list = wrapped_list
                        idx = end
                        continue
                    if "id" in obj:
                        individual_objs.append(obj)
                        idx = end
                        continue
            except json.JSONDecodeError:
                pass
        idx += 1

    if best_list:
        return [x for x in best_list if isinstance(x, dict)]
    return individual_objs


def _extract_json_updates(raw_content: str, task: str = "proofread") -> Dict[int, str]:
    """
    Parse model JSON response (bare array, fenced code block, {"segments": [...]},
    responses with `<think>...</think>` blocks, or truncated JSON arrays)
    into a mapping `{segment_id: updated_text}` (where `""` means explicitly dropped).
    """
    text = _strip_thinking_blocks(raw_content or "")
    if not text:
        raise ValueError("LLM returned empty content.")

    fences = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in reversed(fences):
        parsed = _try_parse_json_candidate(block.strip())
        if parsed is not None:
            updates = _items_to_updates(parsed, task)
            if updates or len(parsed) == 0:
                return updates

    parsed = _try_parse_json_candidate(text)
    if parsed is not None:
        return _items_to_updates(parsed, task)

    salvaged = _salvage_json_objects(text)
    if salvaged:
        updates = _items_to_updates(salvaged, task)
        if updates:
            return updates

    preview = text[:200].replace("\n", "\\n")
    raise ValueError(f"Could not parse JSON segment updates from LLM response (preview: {preview!r})")


def _target_language_to_width_hint(target_language: Optional[str]) -> Optional[str]:
    """
    Map translation target language to a language code hint for subtitle line-width wrapping
    (e.g., 40 chars for CJK, 80 chars for Latin).
    """
    if not target_language:
        return None
    norm = target_language.strip().lower()
    if any(k in norm for k in ("中文", "汉语", "漢語", "chinese", "zh", "cantonese", "粤语", "粵語")):
        return "zh"
    if any(k in norm for k in ("日本", "日语", "日語", "japanese", "ja")):
        return "ja"
    if any(k in norm for k in ("english", "英文", "英语", "英語", "en")):
        return "en"
    return None


def _build_system_prompt(task: str, target_language: str, custom_prompt: Optional[str]) -> str:
    if task == "translate":
        base = DEFAULT_LLM_TRANSLATE_PROMPT.format(target_language=target_language)
    elif task == "bilingual":
        base = DEFAULT_LLM_BILINGUAL_PROMPT.format(target_language=target_language)
    else:
        base = DEFAULT_LLM_PROOFREAD_PROMPT

    if custom_prompt and custom_prompt.strip():
        return base + "\n\nAdditional user instructions:\n" + custom_prompt.strip()
    return base


def _read_sse_content(
    resp: requests.Response,
    deadline: Optional[float],
    total_timeout: Optional[float],
    start_ts: float,
    on_chunk: Optional[Callable[[int, float], None]] = None,
) -> Tuple[str, Optional[str]]:
    content_parts: List[str] = []
    received_chars = 0
    last_report_ts = start_ts
    finish_reason: Optional[str] = None

    for raw_line in resp.iter_lines(decode_unicode=True):
        now = time.monotonic()
        if deadline is not None:
            remaining = deadline - now
            if remaining <= 0:
                raise TimeoutError(f"LLM stream exceeded total timeout of {total_timeout:.0f}s")
            _set_raw_socket_timeout(resp, remaining)

        if not raw_line:
            continue
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        choices = chunk.get("choices") or []
        if not choices:
            continue
        first = choices[0]
        if first.get("finish_reason"):
            finish_reason = str(first["finish_reason"])

        delta = first.get("delta")
        if isinstance(delta, dict):
            piece = _extract_text_from_content(delta.get("content"))
            if piece:
                content_parts.append(piece)
                received_chars += len(piece)
            else:
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    received_chars += len(reasoning)
        else:
            msg = first.get("message")
            if isinstance(msg, dict):
                piece = _extract_text_from_content(msg.get("content"))
                if piece:
                    content_parts.append(piece)
                    received_chars += len(piece)

        if on_chunk is not None and (now - last_report_ts) >= 3.0:
            last_report_ts = now
            try:
                on_chunk(received_chars, now - start_ts)
            except Exception:
                pass

    return "".join(content_parts), finish_reason


def _call_chat_completions(
    endpoint: str,
    api_key: Optional[str],
    model: str,
    system_prompt: str,
    user_payload: str,
    timeout: Optional[float] = DEFAULT_LLM_TIMEOUT,
    stream: bool = True,
    on_chunk: Optional[Callable[[int, float], None]] = None,
) -> Tuple[str, Optional[str]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    total_timeout: Optional[float] = None
    if timeout is not None and float(timeout) > 0:
        total_timeout = float(timeout)

    connect_timeout = min(30.0, total_timeout) if total_timeout is not None else 30.0
    req_timeout = (connect_timeout, total_timeout)

    body: Dict[str, Any] = {
        "model": model,
        "temperature": 0.15,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
    }
    if stream:
        body["stream"] = True

    start_ts = time.monotonic()
    deadline = (start_ts + total_timeout) if total_timeout is not None else None

    with requests.post(endpoint, headers=headers, json=body, timeout=req_timeout, stream=stream) as resp:
        if resp.status_code == 400 and stream and "stream" in (resp.text or "").lower():
            return _call_chat_completions(
                endpoint=endpoint,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                user_payload=user_payload,
                timeout=timeout,
                stream=False,
                on_chunk=on_chunk,
            )

        if resp.status_code >= 400:
            raise _HttpStatusError(
                resp.status_code,
                f"LLM API returned HTTP {resp.status_code}: {resp.text[:400]}",
            )

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if stream and "text/event-stream" in content_type:
            return _read_sse_content(resp, deadline, total_timeout, start_ts, on_chunk=on_chunk)

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM API returned no choices: {data}")
        first = choices[0]
        finish_reason = str(first["finish_reason"]) if first.get("finish_reason") else None
        content = _extract_text_from_content((first.get("message") or {}).get("content"))
        return content, finish_reason


def _resolve_timeout(timeout: Optional[float]) -> Optional[float]:
    if timeout is not None:
        val = float(timeout)
        return val if val > 0 else None
    env_val = os.environ.get("WHISPER_WEBUI_LLM_TIMEOUT")
    if env_val is not None and env_val.strip() != "":
        try:
            val = float(env_val.strip())
            return val if val > 0 else None
        except ValueError:
            pass
    return DEFAULT_LLM_TIMEOUT


def _resolve_batch_size(batch_size: Optional[int]) -> int:
    if batch_size is not None:
        return max(0, int(batch_size))
    env_val = os.environ.get("WHISPER_WEBUI_LLM_BATCH_SIZE")
    if env_val is not None and env_val.strip() != "":
        try:
            return max(0, int(env_val.strip()))
        except ValueError:
            pass
    return DEFAULT_LLM_BATCH_SIZE


def _format_segment_item(idx: int, seg: Dict[str, Any]) -> Dict[str, Any]:
    item: Dict[str, Any] = {"id": idx, "text": seg.get("text", "")}
    start = seg.get("start")
    end = seg.get("end")
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        item["start"] = round(float(start), 2)
        item["end"] = round(float(end), 2)
    return item


def _collect_processed_history(
    updated_segments: List[Dict[str, Any]],
    before_idx: int,
    dropped_indices: Set[int],
    max_segments: int = DEFAULT_HISTORY_MAX_SEGMENTS,
    max_chars: int = DEFAULT_HISTORY_MAX_CHARS,
) -> List[Dict[str, Any]]:
    """
    Gather previously processed (non-dropped) segments before `before_idx` so batched
    requests keep full cross-batch context (terminology, tone, and repetition detection)
    while staying safely within context-window budgets on multi-hour videos.
    """
    if before_idx <= 0:
        return []

    selected: List[Dict[str, Any]] = []
    used_chars = 0
    for i in range(before_idx - 1, -1, -1):
        if i in dropped_indices:
            continue
        txt = (updated_segments[i].get("text") or "").strip()
        if not txt:
            continue
        item = _format_segment_item(i, updated_segments[i])
        approx_len = len(txt) + 32
        if selected and (len(selected) >= max_segments or used_chars + approx_len > max_chars):
            break
        selected.append(item)
        used_chars += approx_len

    selected.reverse()
    return selected


def _build_user_message(
    updated_segments: List[Dict[str, Any]],
    indices: List[int],
    normalized_task: str,
    effective_target_lang: str,
    dropped_indices: Optional[Set[int]] = None,
) -> str:
    first_idx = indices[0]
    history = _collect_processed_history(updated_segments, first_idx, dropped_indices or set())
    batch_items = [_format_segment_item(i, updated_segments[i]) for i in indices]

    payload_obj: Dict[str, Any] = {"segments": batch_items}
    if history:
        payload_obj["previously_processed_readonly"] = history

    if normalized_task == "bilingual":
        instruction = (
            f"Clean ASR errors/hallucinations and translate the following segments into {effective_target_lang}. "
            "Return ONLY a JSON array `[{\"id\": ..., \"translation\": ..., \"original\": ...}]` "
            "(use empty strings for hallucinated/spam repeats to drop) for every id in `segments`:\n"
        )
    elif normalized_task == "translate":
        instruction = (
            f"Clean ASR errors/hallucinations and translate the following segments into {effective_target_lang}. "
            "Return ONLY a JSON array `[{\"id\": ..., \"text\": ...}]` "
            "(use `\"\"` for hallucinated/spam repeats to drop) for every id in `segments`:\n"
        )
    else:
        instruction = (
            "Clean ASR errors/hallucinations and proofread the following transcript segments. "
            "Return ONLY a JSON array `[{\"id\": ..., \"text\": ...}]` "
            "(use `\"\"` for hallucinated/spam repeats to drop) for every id in `segments`:\n"
        )

    return instruction + json.dumps(payload_obj, ensure_ascii=False)


def _apply_updates(
    updated_segments: List[Dict[str, Any]],
    indices: List[int],
    updates: Dict[int, str],
    normalized_task: str,
    dropped_indices: Set[int],
) -> Tuple[List[int], int]:
    """
    Apply parsed updates to `updated_segments`.
    - Explicitly empty `""` updates mark the segment as dropped (removed from final output).
    - Absent IDs are returned in `missing` for follow-up retry.
    Returns `(missing_indices, dropped_in_call)`.
    """
    missing: List[int] = []
    dropped_count = 0
    for idx in indices:
        if idx not in updates:
            missing.append(idx)
            continue
        new_text = updates[idx]
        if not new_text.strip():
            dropped_indices.add(idx)
            dropped_count += 1
            continue
        dropped_indices.discard(idx)
        if normalized_task == "bilingual" and "\n" not in new_text:
            orig_fallback = (updated_segments[idx].get("text") or "").strip()
            if orig_fallback and orig_fallback != new_text:
                new_text = f"{new_text}\n{orig_fallback}"
        if updated_segments[idx].get("text") != new_text:
            updated_segments[idx]["text"] = new_text
            # Clear stale word-level tokens so SRT/VTT exports the refined/translated text
            updated_segments[idx].pop("words", None)
    return missing, dropped_count


def postprocess_result_with_llm(
    whisper_result: Dict[str, Any],
    enabled: bool = False,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    custom_prompt: Optional[str] = None,
    task: str = "proofread",
    target_language: str = "简体中文",
    batch_size: Optional[int] = None,
    timeout: Optional[float] = None,
    max_consecutive_failures: int = DEFAULT_LLM_MAX_CONSECUTIVE_FAILURES,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Clean ASR defects (repetition loops, hallucinations, typos, stutters) and proofread/translate
    transcript segments using any custom OpenAI-compatible Chat Completions API.
    Modes (`task`):
    - "proofread": clean ASR errors/hallucinations and proofread in the original language.
    - "translate": clean ASR errors/hallucinations and translate into `target_language`.
    - "bilingual": clean ASR errors/hallucinations and output bilingual subtitles (`translation\\noriginal`).

    `batch_size`:
    - `0` (default): send the entire subtitle in one request for global context (with automatic
      continuation / chunked fallback if truncated or too large for output token limits).
    - `>0`: send in batches of `batch_size` segments, attaching all previously processed segments
      as rolling read-only history (`previously_processed_readonly`).

    Strictly preserves all remaining segment timestamps and speaker labels.
    """
    if not enabled:
        return whisper_result

    segments = whisper_result.get("segments") or []
    if not segments:
        return whisper_result

    normalized_task = (task or "proofread").strip().lower()
    if normalized_task not in LLM_TASK_VALUES:
        raise ValueError(
            f"Unsupported llm_task '{task}'. Expected one of: {', '.join(LLM_TASK_VALUES)}"
        )

    effective_target_lang = (target_language or "简体中文").strip()
    effective_base_url = (api_base_url or os.environ.get("WHISPER_WEBUI_LLM_BASE_URL") or "").strip()
    effective_key = (api_key or os.environ.get("WHISPER_WEBUI_LLM_API_KEY") or "").strip() or None
    effective_model = (model or os.environ.get("WHISPER_WEBUI_LLM_MODEL") or "gpt-4o-mini").strip()
    effective_timeout = _resolve_timeout(timeout)
    raw_batch_size = _resolve_batch_size(batch_size)
    is_full_mode = raw_batch_size == 0
    effective_batch_size = len(segments) if is_full_mode else raw_batch_size
    endpoint = normalize_chat_completions_url(effective_base_url)

    system_prompt = _build_system_prompt(normalized_task, effective_target_lang, custom_prompt)

    total_segments = len(segments)
    total_batches = (total_segments + effective_batch_size - 1) // effective_batch_size
    timeout_label = f"{effective_timeout:.0f}s" if effective_timeout is not None else "unlimited"
    mode_label = "full-subtitle (single-shot)" if is_full_mode else f"batched (batch_size={effective_batch_size}, rolling history)"

    print(
        f"[LLM Post-Process] Running task='{normalized_task}' (target='{effective_target_lang}') "
        f"on {total_segments} segments in {total_batches} batch(es) [{mode_label}, timeout={timeout_label}] "
        f"via {endpoint} (model={effective_model})",
        flush=True,
    )

    def _report_progress(ratio: float, desc: str) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(max(0.0, min(1.0, float(ratio))), desc)
        except Exception:
            pass

    updated_segments = [dict(seg) for seg in segments]
    dropped_indices: Set[int] = set()
    consecutive_failures = 0
    succeeded_batches = 0
    failed_batches = 0
    aborted_early = False

    def _run_indices(indices: List[int], on_chunk_cb: Optional[Callable[[int, float], None]]) -> Tuple[List[int], int]:
        user_message = _build_user_message(
            updated_segments,
            indices,
            normalized_task,
            effective_target_lang,
            dropped_indices=dropped_indices,
        )
        raw_reply, finish_reason = _call_chat_completions(
            endpoint=endpoint,
            api_key=effective_key,
            model=effective_model,
            system_prompt=system_prompt,
            user_payload=user_message,
            timeout=effective_timeout,
            stream=True,
            on_chunk=on_chunk_cb,
        )
        if not raw_reply.strip():
            raise ValueError(f"LLM returned empty content (finish_reason={finish_reason!r})")
        updates = _extract_json_updates(raw_reply, task=normalized_task)
        return _apply_updates(updated_segments, indices, updates, normalized_task, dropped_indices)

    for batch_idx, start_idx in enumerate(range(0, total_segments, effective_batch_size), start=1):
        end_idx = min(total_segments, start_idx + effective_batch_size)
        indices = list(range(start_idx, end_idx))

        _report_progress(
            start_idx / total_segments,
            f"LLM 字幕后处理：第 {batch_idx}/{total_batches} 批（{start_idx + 1}–{end_idx}/{total_segments} 条）请求中...",
        )
        print(
            f"[LLM Post-Process] Batch {batch_idx}/{total_batches} [{start_idx}..{end_idx - 1}] requesting...",
            flush=True,
        )

        batch_start_ts = time.monotonic()

        def _on_stream_chunk(chars: int, elapsed: float, _b=batch_idx, _s=start_idx):
            _report_progress(
                _s / total_segments,
                f"LLM 字幕后处理：第 {_b}/{total_batches} 批生成中（已用 {elapsed:.0f}s，已接收 {chars} 字符）...",
            )

        try:
            missing, dropped_in_batch = _run_indices(indices, _on_stream_chunk)

            # Continue automatically if the reply dropped or truncated some IDs
            # (especially important in full-subtitle single-shot mode if output hits max_tokens).
            if missing and len(missing) < len(indices):
                print(
                    f"[LLM Post-Process] Batch {batch_idx}/{total_batches}: {len(missing)}/{len(indices)} "
                    f"segments missing from reply; continuing remaining IDs {missing[0]}..{missing[-1]}...",
                    flush=True,
                )
                remaining = list(missing)
                still_missing: List[int] = []
                cont_chunk = TRUNCATION_CONTINUATION_CHUNK_SIZE if is_full_mode else len(remaining)
                cont_failures = 0
                for c_start in range(0, len(remaining), max(1, cont_chunk)):
                    sub_ids = remaining[c_start:c_start + max(1, cont_chunk)]
                    _report_progress(
                        sub_ids[0] / total_segments,
                        f"LLM 字幕续传补全：第 {sub_ids[0] + 1}–{sub_ids[-1] + 1}/{total_segments} 条...",
                    )
                    try:
                        sub_miss, sub_drop = _run_indices(sub_ids, _on_stream_chunk)
                        dropped_in_batch += sub_drop
                        still_missing.extend(sub_miss)
                        cont_failures = 0
                    except Exception as retry_exc:
                        cont_failures += 1
                        still_missing.extend(sub_ids)
                        print(
                            f"[LLM Post-Process] WARNING: Continuation for IDs [{sub_ids[0]}..{sub_ids[-1]}] "
                            f"failed ({retry_exc}); keeping original text for these {len(sub_ids)} segment(s).",
                            flush=True,
                        )
                        if _is_fatal_llm_error(retry_exc) or (
                            max_consecutive_failures > 0 and cont_failures >= max_consecutive_failures
                        ):
                            still_missing.extend(remaining[c_start + max(1, cont_chunk):])
                            break
                missing = still_missing

            handled = len(indices) - len(missing)
            elapsed = time.monotonic() - batch_start_ts
            consecutive_failures = 0
            succeeded_batches += 1
            print(
                f"[LLM Post-Process] Batch {batch_idx}/{total_batches} [{start_idx}..{end_idx - 1}]: "
                f"processed {handled}/{len(indices)} segments (dropped {dropped_in_batch} hallucinated/spam) in {elapsed:.1f}s",
                flush=True,
            )
            _report_progress(
                end_idx / total_segments,
                f"LLM 字幕后处理：已完成 {batch_idx}/{total_batches} 批（{end_idx}/{total_segments} 条，清理 {len(dropped_indices)} 条幻觉重复）",
            )
        except Exception as exc:
            elapsed = time.monotonic() - batch_start_ts

            # On non-fatal, non-timeout failures (e.g. malformed JSON / oversized single-shot),
            # split into smaller sub-batches (each carrying rolling history) and retry once.
            rescued = False
            if (not _is_fatal_llm_error(exc)) and (not _is_timeout_error(exc)) and len(indices) >= 6:
                if is_full_mode and len(indices) > TRUNCATION_CONTINUATION_CHUNK_SIZE * 2:
                    sub_chunks = [
                        indices[k:k + TRUNCATION_CONTINUATION_CHUNK_SIZE]
                        for k in range(0, len(indices), TRUNCATION_CONTINUATION_CHUNK_SIZE)
                    ]
                else:
                    mid = len(indices) // 2
                    sub_chunks = [indices[:mid], indices[mid:]]

                print(
                    f"[LLM Post-Process] WARNING: Batch {batch_idx}/{total_batches} [{start_idx}..{end_idx - 1}] "
                    f"failed after {elapsed:.1f}s ({exc}); splitting into {len(sub_chunks)} sub-batch(es) with rolling history...",
                    flush=True,
                )
                sub_handled = 0
                sub_consec_fail = 0
                for sub_indices in sub_chunks:
                    try:
                        sub_missing, _ = _run_indices(sub_indices, _on_stream_chunk)
                        sub_handled += len(sub_indices) - len(sub_missing)
                        sub_consec_fail = 0
                    except Exception as sub_exc:
                        sub_consec_fail += 1
                        print(
                            f"[LLM Post-Process] WARNING: Sub-batch [{sub_indices[0]}..{sub_indices[-1]}] "
                            f"also failed ({sub_exc}); keeping original text.",
                            flush=True,
                        )
                        if _is_fatal_llm_error(sub_exc) or (
                            max_consecutive_failures > 0 and sub_consec_fail >= max_consecutive_failures
                        ):
                            break
                if sub_handled > 0:
                    rescued = True
                    consecutive_failures = 0
                    succeeded_batches += 1
                    total_elapsed = time.monotonic() - batch_start_ts
                    print(
                        f"[LLM Post-Process] Batch {batch_idx}/{total_batches} [{start_idx}..{end_idx - 1}] "
                        f"rescued via split: processed {sub_handled}/{len(indices)} segments in {total_elapsed:.1f}s",
                        flush=True,
                    )
                    _report_progress(
                        end_idx / total_segments,
                        f"LLM 字幕后处理：已完成 {batch_idx}/{total_batches} 批（分批重试恢复 {sub_handled}/{len(indices)} 条）",
                    )

            if rescued:
                continue

            failed_batches += 1
            consecutive_failures += 1
            print(
                f"[LLM Post-Process] WARNING: Batch {batch_idx}/{total_batches} [{start_idx}..{end_idx - 1}] "
                f"failed after {elapsed:.1f}s ({exc}); keeping original text.",
                flush=True,
            )

            if _is_fatal_llm_error(exc):
                aborted_early = True
                print(
                    "[LLM Post-Process] ERROR: Fatal API/connection error detected; "
                    "aborting remaining batches and keeping original text.",
                    flush=True,
                )
                _report_progress(1.0, f"LLM 接口连接/鉴权失败，已终止并保留剩余原文：{exc}")
                break

            if max_consecutive_failures > 0 and consecutive_failures >= max_consecutive_failures:
                aborted_early = True
                print(
                    f"[LLM Post-Process] WARNING: {consecutive_failures} consecutive batches failed/timed out; "
                    "aborting remaining batches to avoid hanging (keeping original text for remaining segments).",
                    flush=True,
                )
                _report_progress(
                    1.0,
                    f"LLM 连续 {consecutive_failures} 批超时/失败，已提前结束并保留剩余原文",
                )
                break

            _report_progress(
                end_idx / total_segments,
                f"LLM 第 {batch_idx}/{total_batches} 批超时/失败（已保留原文），继续处理下一批...",
            )

    final_segments = [seg for i, seg in enumerate(updated_segments) if i not in dropped_indices]
    # Safety guard: if an unexpectedly broken model dropped every single segment of a multi-segment transcript, keep originals
    if total_segments > 3 and len(final_segments) == 0:
        print(
            "[LLM Post-Process] WARNING: Model attempted to drop all segments; preserving original segments as safety fallback.",
            flush=True,
        )
        final_segments = updated_segments
        dropped_indices.clear()

    print(
        f"[LLM Post-Process] Finished: {succeeded_batches}/{total_batches} batches succeeded, "
        f"{failed_batches} failed, dropped={len(dropped_indices)}/{total_segments}, aborted_early={aborted_early}.",
        flush=True,
    )
    if not aborted_early:
        if failed_batches > 0:
            _report_progress(
                1.0,
                f"⚠️ LLM 后处理部分失败：成功 {succeeded_batches}/{total_batches} 批，失败 {failed_batches} 批（已清理 {len(dropped_indices)} 条幻觉重复）",
            )
        else:
            _report_progress(
                1.0,
                f"LLM 字幕后处理完成（成功 {succeeded_batches}/{total_batches} 批，已清理 {len(dropped_indices)} 条幻觉重复）",
            )

    result = whisper_result.copy()
    result["segments"] = final_segments
    joiner = "\n" if normalized_task == "bilingual" else " "
    result["text"] = joiner.join((seg.get("text") or "").strip() for seg in final_segments).strip()

    # Adjust language metadata when translating into CJK so SRT/VTT line width wraps cleanly (40 chars)
    if normalized_task in ("translate", "bilingual") and succeeded_batches > 0:
        width_hint = _target_language_to_width_hint(effective_target_lang)
        if width_hint:
            result["language"] = width_hint

    return result
