"""
Bear Whisper 📊 — Bilingual (ZH/EN) & Light/Dark Gradio 5 WebUI.
"""

from typing import Tuple
import gradio as gr

from src.alignment import ALIGNMENT_VALUES, has_alignment_libraries
from src.config import VAD_CHOICES, VAD_INITIAL_PROMPT_MODE_VALUES, ApplicationConfig
from src.diarization.diarization import DIARIZATION_BACKENDS, Diarization
from src.i18n import UI_LANGUAGES, get_color_theme_choices, tr
from src.languages import get_language_names
from src.llmPostProcess import LLM_TARGET_LANGUAGES, LLM_TASK_VALUES
from src.presets import (
    DEFAULT_PRESET_NAME,
    copy_preset_as_custom,
    delete_custom_preset,
    get_preset_choices,
    get_preset_display_label,
    is_custom_preset_name,
    resolve_preset_values,
    save_custom_preset,
)
from src.vocalIsolation import VOCAL_ISOLATION_VALUES, has_vocal_isolation_libraries

INIT_THEME_JS = """
() => {
    try {
        const savedMode = localStorage.getItem('bear-whisper-theme');
        const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
        const useDark = savedMode ? (savedMode === 'dark') : prefersDark;
        document.documentElement.classList.toggle('dark', useDark);
        document.body.classList.toggle('dark', useDark);

        const savedPalette = localStorage.getItem('bear-whisper-color-theme') || 'bear-amber';
        document.documentElement.setAttribute('data-bw-theme', savedPalette);
        document.body.setAttribute('data-bw-theme', savedPalette);
    } catch (e) {}
}
"""

TOGGLE_THEME_JS = """
() => {
    const isDark = document.documentElement.classList.contains('dark') || document.body.classList.contains('dark');
    const nextDark = !isDark;
    document.documentElement.classList.toggle('dark', nextDark);
    document.body.classList.toggle('dark', nextDark);
    try {
        localStorage.setItem('bear-whisper-theme', nextDark ? 'dark' : 'light');
    } catch (e) {}
}
"""

APPLY_COLOR_THEME_JS = """
(palette) => {
    const chosen = palette || 'bear-amber';
    document.documentElement.setAttribute('data-bw-theme', chosen);
    document.body.setAttribute('data-bw-theme', chosen);
    try {
        localStorage.setItem('bear-whisper-color-theme', chosen);
    } catch (e) {}
}
"""

# Full Tailwind-style primary scales + tinted light/dark surfaces so Gradio 5's
# --primary-*, --block-title-*, --block-label-*, --button-primary-*, tabs, radios & checkboxes
# all change together seamlessly in both light and dark modes.
_THEME_PALETTES = {
    "bear-amber": {
        "scale": {
            50: "#fffbeb", 100: "#fef3c7", 200: "#fde68a", 300: "#fcd34d", 400: "#fbbf24",
            500: "#f59e0b", 600: "#d97706", 700: "#b45309", 800: "#92400e", 900: "#78350f", 950: "#451a03",
        },
        "light_bg": "#fffdf7",
        "dark_bg": "#11100d", "dark_p1": "#1a1712", "dark_p2": "#241f18",
    },
    "ocean-blue": {
        "scale": {
            50: "#f0f9ff", 100: "#e0f2fe", 200: "#bae6fd", 300: "#7dd3fc", 400: "#38bdf8",
            500: "#0ea5e9", 600: "#0284c7", 700: "#0369a1", 800: "#075985", 900: "#0c4a6e", 950: "#082f49",
        },
        "light_bg": "#f0f9ff",
        "dark_bg": "#0b1220", "dark_p1": "#111b2e", "dark_p2": "#162238",
    },
    "forest-emerald": {
        "scale": {
            50: "#ecfdf5", 100: "#d1fae5", 200: "#a7f3d0", 300: "#6ee7b7", 400: "#34d399",
            500: "#10b981", 600: "#059669", 700: "#047857", 800: "#065f46", 900: "#064e3b", 950: "#022c22",
        },
        "light_bg": "#f0fdf4",
        "dark_bg": "#071712", "dark_p1": "#0d221b", "dark_p2": "#122d24",
    },
    "violet-nebula": {
        "scale": {
            50: "#f5f3ff", 100: "#ede9fe", 200: "#ddd6fe", 300: "#c4b5fd", 400: "#a78bfa",
            500: "#8b5cf6", 600: "#7c3aed", 700: "#6d28d9", 800: "#5b21b6", 900: "#4c1d95", 950: "#2e1065",
        },
        "light_bg": "#f5f3ff",
        "dark_bg": "#120d1f", "dark_p1": "#1a132c", "dark_p2": "#221938",
    },
    "rose-sakura": {
        "scale": {
            50: "#fff1f2", 100: "#ffe4e6", 200: "#fecdd3", 300: "#fda4af", 400: "#fb7185",
            500: "#f43f5e", 600: "#e11d48", 700: "#be123c", 800: "#9f1239", 900: "#881337", 950: "#4c0519",
        },
        "light_bg": "#fff1f2",
        "dark_bg": "#1a0c12", "dark_p1": "#24111a", "dark_p2": "#2e1621",
    },
    "monochrome-ink": {
        "scale": {
            50: "#fafafa", 100: "#f4f4f5", 200: "#e4e4e7", 300: "#d4d4d8", 400: "#a1a1aa",
            500: "#52525b", 600: "#3f3f46", 700: "#27272a", 800: "#18181b", 900: "#18181b", 950: "#09090b",
        },
        "light_bg": "#fafafa",
        "dark_bg": "#09090b", "dark_p1": "#141417", "dark_p2": "#1c1c21",
    },
}


def _build_custom_css() -> str:
    parts = [
        """
.bw-topbar {
    align-items: center;
    gap: 12px;
}
.bw-stats-card {
    padding: 10px 14px;
    border-radius: 10px;
    border: 1px solid var(--border-color-accent);
    background: var(--background-fill-secondary);
}
"""
    ]
    for name, cfg in _THEME_PALETTES.items():
        s = cfg["scale"]
        primary_vars = "\n".join(
            [f"    --primary-{k}: {v};\n    --secondary-{k}: {v};" for k, v in s.items()]
        )
        parts.append(
            f"""
:root[data-bw-theme="{name}"],
body[data-bw-theme="{name}"] {{
{primary_vars}
    --body-background-fill: {cfg['light_bg']};
    --color-accent: {s[600]};
    --color-accent-soft: {s[100]};
    --border-color-accent: {s[300]};
    --block-label-background-fill: {s[100]};
    --block-label-text-color: {s[700]};
    --block-title-background-fill: {s[100]};
    --block-title-text-color: {s[700]};
    --stat-background-fill: {s[300]};
    --slider-color: {s[500]};
    --link-text-color: {s[600]};
    --link-text-color-hover: {s[700]};
    --checkbox-background-color-selected: {s[600]};
    --checkbox-border-color-selected: {s[600]};
    --checkbox-border-color-focus: {s[500]};
    --checkbox-label-background-fill-selected: {s[500]};
    --input-border-color-focus: {s[500]};
    --button-primary-background-fill: linear-gradient(90deg, {s[500]}, {s[600]});
    --button-primary-background-fill-hover: linear-gradient(90deg, {s[400]}, {s[500]});
    --button-primary-border-color: {s[600]};
    --button-primary-border-color-hover: {s[500]};
    --button-primary-text-color: #ffffff;
}}

:root.dark[data-bw-theme="{name}"],
body.dark[data-bw-theme="{name}"],
.dark[data-bw-theme="{name}"] {{
{primary_vars}
    --body-background-fill: {cfg['dark_bg']};
    --background-fill-primary: {cfg['dark_p1']};
    --background-fill-secondary: {cfg['dark_p2']};
    --color-accent: {s[400]};
    --color-accent-soft: {s[900]};
    --border-color-accent: {s[600]};
    --block-label-background-fill: {s[700]};
    --block-label-text-color: #ffffff;
    --block-title-background-fill: {s[700]};
    --block-title-text-color: #ffffff;
    --stat-background-fill: {s[600]};
    --slider-color: {s[500]};
    --link-text-color: {s[400]};
    --link-text-color-hover: {s[300]};
    --checkbox-background-color-selected: {s[600]};
    --checkbox-border-color-selected: {s[400]};
    --checkbox-border-color-focus: {s[500]};
    --checkbox-label-background-fill-selected: {s[600]};
    --input-border-color-focus: {s[400]};
    --button-primary-background-fill: linear-gradient(90deg, {s[600]}, {s[700]});
    --button-primary-background-fill-hover: linear-gradient(90deg, {s[500]}, {s[600]});
    --button-primary-border-color: {s[500]};
    --button-primary-border-color-hover: {s[400]};
    --button-primary-text-color: #ffffff;
}}
"""
        )
    return "\n".join(parts)


CUSTOM_CSS = _build_custom_css()


def _header_markdown(ui_lang: str, app_config: ApplicationConfig) -> str:
    if app_config.input_audio_max_duration > 0:
        max_len_note = tr(ui_lang, "max_len_limited", sec=app_config.input_audio_max_duration)
    else:
        max_len_note = tr(ui_lang, "max_len_unlimited")
    return tr(ui_lang, "header_md", max_len_note=max_len_note)


def build_demo(ui, app_config: ApplicationConfig) -> Tuple[gr.Blocks, bool]:
    whisper_models = app_config.get_model_names()
    auto_lang_label = "自动检测"
    sorted_lang_names = sorted(get_language_names())

    def _lang_choices(lang_code: str):
        return [(tr(lang_code, "auto_detect_label"), auto_lang_label)] + [(n, n) for n in sorted_lang_names]

    language_choices = _lang_choices("中文")
    default_lang_value = app_config.language if app_config.language else auto_lang_label

    has_vocal_isolation_libs = has_vocal_isolation_libraries()
    has_alignment_libs = has_alignment_libraries()
    has_diarization_libs = Diarization.has_libraries()

    if not has_diarization_libs:
        print("Diarization libraries not found - disabling diarization")
        app_config.diarization = False

    is_queue_mode = app_config.queue_concurrency_count is not None and app_config.queue_concurrency_count > 0
    preset_choices = get_preset_choices("中文")
    initial_preset_desc, _ = resolve_preset_values(DEFAULT_PRESET_NAME, app_config, whisper_models, ui_lang="中文")

    def _apply_simple_preset(preset_name: str, lang_ui: str):
        desc, vals = resolve_preset_values(preset_name, app_config, whisper_models, ui_lang=lang_ui)
        lang_val = vals["language"] if vals["language"] else auto_lang_label
        return (
            desc,
            vals["model"],
            lang_val,
            vals["task"],
            vals["vocal_isolation"],
            vals["vad"],
            vals["vad_merge_window"],
            vals["vad_max_merge_size"],
            vals["word_timestamps"],
            vals["highlight_words"],
            vals["alignment"],
            vals["diarization"] if has_diarization_libs else False,
            vals["diarization_backend"],
            vals["diarization_speakers"],
            vals["include_speaker_in_subtitles"],
            vals["llm_postprocess"],
            vals["llm_task"],
            vals["llm_target_language"],
        )

    def _apply_full_preset(preset_name: str, lang_ui: str):
        desc, vals = resolve_preset_values(preset_name, app_config, whisper_models, ui_lang=lang_ui)
        lang_val = vals["language"] if vals["language"] else auto_lang_label
        return (
            desc,
            vals["model"],
            lang_val,
            vals["task"],
            vals["vocal_isolation"],
            vals["vad"],
            vals["vad_merge_window"],
            vals["vad_max_merge_size"],
            vals["vad_padding"],
            vals["vad_prompt_window"],
            vals["vad_initial_prompt_mode"],
            vals["word_timestamps"],
            vals["highlight_words"],
            vals["alignment"],
            vals["initial_prompt"],
            vals["hotwords"],
            vals["temperature"],
            vals["beam_size"],
            vals["condition_on_previous_text"],
            vals["hallucination_silence_threshold"],
            vals["repetition_penalty"],
            vals["no_repeat_ngram_size"],
            vals["diarization"] if has_diarization_libs else False,
            vals["diarization_backend"],
            vals["diarization_speakers"],
            vals["diarization_min_speakers"],
            vals["diarization_max_speakers"],
            vals["include_speaker_in_subtitles"],
            vals["llm_postprocess"],
            vals["llm_task"],
            vals["llm_target_language"],
            vals["llm_api_base_url"],
            vals["llm_model"],
            vals["llm_prompt"],
            vals["llm_timeout"],
            vals["llm_batch_size"],
        )

    def _save_simple_custom_preset(
        lang_ui, current_preset, new_name, new_desc,
        model, lang, task, vocal, vad, merge_win, max_merge,
        word_ts, highlight, alignment,
        diar, diar_backend, diar_spk, include_spk,
        llm_en, llm_task, llm_lang,
    ):
        is_en = (lang_ui or "").strip().lower().startswith("en")
        target_name = (new_name or "").strip()
        if not target_name and is_custom_preset_name(current_preset):
            target_name = current_preset
        try:
            saved = save_custom_preset(
                name=target_name,
                description=new_desc,
                values={
                    "model": model,
                    "language": None if (not lang or lang == auto_lang_label) else lang,
                    "task": task,
                    "vocal_isolation": vocal,
                    "vad": vad,
                    "vad_merge_window": merge_win,
                    "vad_max_merge_size": max_merge,
                    "word_timestamps": word_ts,
                    "highlight_words": highlight,
                    "alignment": alignment,
                    "diarization": diar,
                    "diarization_backend": diar_backend,
                    "diarization_speakers": diar_spk,
                    "include_speaker_in_subtitles": include_spk,
                    "llm_postprocess": llm_en,
                    "llm_task": llm_task,
                    "llm_target_language": llm_lang,
                },
            )
            choices = get_preset_choices(lang_ui)
            desc_md, _ = resolve_preset_values(saved.name, app_config, whisper_models, ui_lang=lang_ui)
            disp = get_preset_display_label(saved, lang_ui)
            msg = (
                f"✅ Saved custom preset: **{disp}** (`user_presets.json`)"
                if is_en
                else f"✅ 已保存自定义预设：**{disp}**（已持久化到 `user_presets.json`）"
            )
            return (
                gr.update(choices=choices, value=saved.name),
                gr.update(choices=choices),
                desc_md,
                msg,
            )
        except Exception as exc:
            err = f"❌ Save failed: {exc}" if is_en else f"❌ 保存失败：{exc}"
            return gr.update(), gr.update(), gr.update(), err

    def _save_full_custom_preset(
        lang_ui, current_preset, new_name, new_desc,
        model, lang, task, vocal, vad, merge_win, max_merge, padding, prompt_win, prompt_mode,
        word_ts, highlight, alignment,
        initial_prompt, hotwords, temp, beam_size, cond_prev,
        halluc_sil, rep_pen, ngram,
        diar, diar_backend, diar_spk, diar_min, diar_max, include_spk,
        llm_en, llm_task, llm_lang, llm_url, llm_model, llm_prompt, llm_timeout, llm_batch_size,
    ):
        is_en = (lang_ui or "").strip().lower().startswith("en")
        target_name = (new_name or "").strip()
        if not target_name and is_custom_preset_name(current_preset):
            target_name = current_preset
        try:
            saved = save_custom_preset(
                name=target_name,
                description=new_desc,
                values={
                    "model": model,
                    "language": None if (not lang or lang == auto_lang_label) else lang,
                    "task": task,
                    "vocal_isolation": vocal,
                    "vad": vad,
                    "vad_merge_window": merge_win,
                    "vad_max_merge_size": max_merge,
                    "vad_padding": padding,
                    "vad_prompt_window": prompt_win,
                    "vad_initial_prompt_mode": prompt_mode,
                    "word_timestamps": word_ts,
                    "highlight_words": highlight,
                    "alignment": alignment,
                    "initial_prompt": initial_prompt,
                    "hotwords": hotwords,
                    "temperature": temp,
                    "beam_size": beam_size,
                    "condition_on_previous_text": cond_prev,
                    "hallucination_silence_threshold": halluc_sil,
                    "repetition_penalty": rep_pen,
                    "no_repeat_ngram_size": ngram,
                    "diarization": diar,
                    "diarization_backend": diar_backend,
                    "diarization_speakers": diar_spk,
                    "diarization_min_speakers": diar_min,
                    "diarization_max_speakers": diar_max,
                    "include_speaker_in_subtitles": include_spk,
                    "llm_postprocess": llm_en,
                    "llm_task": llm_task,
                    "llm_target_language": llm_lang,
                    "llm_api_base_url": llm_url,
                    "llm_model": llm_model,
                    "llm_prompt": llm_prompt,
                    "llm_timeout": llm_timeout,
                    "llm_batch_size": llm_batch_size,
                },
            )
            choices = get_preset_choices(lang_ui)
            desc_md, _ = resolve_preset_values(saved.name, app_config, whisper_models, ui_lang=lang_ui)
            disp = get_preset_display_label(saved, lang_ui)
            msg = (
                f"✅ Saved full custom preset: **{disp}** (API keys are never written to preset files)"
                if is_en
                else f"✅ 已保存完整自定义预设：**{disp}**（注：出于安全考虑，API Key 不会写入预设文件）"
            )
            return (
                gr.update(choices=choices),
                gr.update(choices=choices, value=saved.name),
                desc_md,
                msg,
            )
        except Exception as exc:
            err = f"❌ Save failed: {exc}" if is_en else f"❌ 保存失败：{exc}"
            return gr.update(), gr.update(), gr.update(), err

    def _copy_preset_handler(lang_ui, current_preset, new_name, new_desc, is_full_tab: bool):
        is_en = (lang_ui or "").strip().lower().startswith("en")
        try:
            copied = copy_preset_as_custom(
                source_preset_name=current_preset,
                new_name=new_name,
                app_config=app_config,
                available_models=whisper_models,
                description=new_desc,
            )
            choices = get_preset_choices(lang_ui)
            desc_md, _ = resolve_preset_values(copied.name, app_config, whisper_models, ui_lang=lang_ui)
            disp = get_preset_display_label(copied, lang_ui)
            msg = (
                f"📋 Duplicated as custom preset: **{disp}**"
                if is_en
                else f"📋 已复制为自定义预设：**{disp}**（微调参数后留空名称点「保存」即可覆盖更新）"
            )
            if is_full_tab:
                return gr.update(choices=choices), gr.update(choices=choices, value=copied.name), desc_md, msg
            return gr.update(choices=choices, value=copied.name), gr.update(choices=choices), desc_md, msg
        except Exception as exc:
            err = f"❌ Duplicate failed: {exc}" if is_en else f"❌ 复制失败：{exc}"
            return gr.update(), gr.update(), gr.update(), err

    def _delete_preset_handler(lang_ui, current_preset, is_full_tab: bool):
        is_en = (lang_ui or "").strip().lower().startswith("en")
        try:
            deleted = delete_custom_preset(current_preset)
            if not deleted:
                msg = f"⚠️ Custom preset not found: {current_preset}" if is_en else f"⚠️ 未找到自定义预设：{current_preset}"
                return gr.update(), gr.update(), gr.update(), msg
            choices = get_preset_choices(lang_ui)
            desc_md, _ = resolve_preset_values(DEFAULT_PRESET_NAME, app_config, whisper_models, ui_lang=lang_ui)
            msg = f"🗑️ Deleted custom preset: **{current_preset}**" if is_en else f"🗑️ 已删除自定义预设：**{current_preset}**"
            if is_full_tab:
                return gr.update(choices=choices), gr.update(choices=choices, value=DEFAULT_PRESET_NAME), desc_md, msg
            return gr.update(choices=choices, value=DEFAULT_PRESET_NAME), gr.update(choices=choices), desc_md, msg
        except Exception as exc:
            err = f"❌ Delete failed: {exc}" if is_en else f"❌ 删除失败：{exc}"
            return gr.update(), gr.update(), gr.update(), err

    def _run_simple_with_stats(
        ui_lang,
        modelName, languageName, urlData, multipleFiles, microphoneData, task,
        vocal_isolation, vad, vadMergeWindow, vadMaxMergeSize,
        word_timestamps, highlight_words, alignment,
        diarization, diarization_backend, diarization_speakers, include_speaker_in_subtitles,
        llm_postprocess, llm_task, llm_target_language,
        progress=gr.Progress(),
    ):
        files, text, vtt = ui.transcribe_webui_simple_progress(
            modelName, languageName, urlData, multipleFiles, microphoneData, task,
            vocal_isolation, vad, vadMergeWindow, vadMaxMergeSize,
            word_timestamps, highlight_words, alignment,
            diarization, diarization_backend, diarization_speakers, include_speaker_in_subtitles,
            llm_postprocess, llm_task, llm_target_language,
            progress=progress,
        )
        return files, text, vtt, ui.format_last_stats_md(ui_lang), ui.format_dashboard_md(ui_lang)

    def _run_full_with_stats(
        ui_lang,
        modelName, languageName, urlData, multipleFiles, microphoneData, task,
        vocal_isolation, vad, vadMergeWindow, vadMaxMergeSize, vadPadding, vadPromptWindow, vadInitialPromptMode,
        word_timestamps, highlight_words, alignment, prepend_punctuations, append_punctuations,
        initial_prompt, hotwords, temperature, best_of, beam_size, patience, length_penalty, suppress_tokens,
        condition_on_previous_text, fp16, temperature_increment_on_fallback,
        compression_ratio_threshold, logprob_threshold, no_speech_threshold,
        hallucination_silence_threshold, repetition_penalty, no_repeat_ngram_size,
        diarization, diarization_backend, diarization_speakers, diarization_min_speakers, diarization_max_speakers,
        include_speaker_in_subtitles,
        llm_postprocess, llm_task, llm_target_language, llm_api_base_url, llm_api_key, llm_model, llm_prompt,
        llm_timeout, llm_batch_size,
        progress=gr.Progress(),
    ):
        files, text, vtt = ui.transcribe_webui_full_progress(
            modelName, languageName, urlData, multipleFiles, microphoneData, task,
            vocal_isolation, vad, vadMergeWindow, vadMaxMergeSize, vadPadding, vadPromptWindow, vadInitialPromptMode,
            word_timestamps, highlight_words, alignment, prepend_punctuations, append_punctuations,
            initial_prompt, hotwords, temperature, best_of, beam_size, patience, length_penalty, suppress_tokens,
            condition_on_previous_text, fp16, temperature_increment_on_fallback,
            compression_ratio_threshold, logprob_threshold, no_speech_threshold,
            hallucination_silence_threshold, repetition_penalty, no_repeat_ngram_size,
            diarization, diarization_backend, diarization_speakers, diarization_min_speakers, diarization_max_speakers,
            include_speaker_in_subtitles,
            llm_postprocess, llm_task, llm_target_language, llm_api_base_url, llm_api_key, llm_model, llm_prompt,
            llm_timeout, llm_batch_size,
            progress=progress,
        )
        return files, text, vtt, ui.format_last_stats_md(ui_lang), ui.format_dashboard_md(ui_lang)

    def _run_extra_with_stats(
        ui_lang,
        languageName, urlData, singleFile, whisper_file,
        highlight_words, alignment,
        diarization, diarization_backend, diarization_speakers, diarization_min_speakers, diarization_max_speakers,
        include_speaker_in_subtitles,
        llm_postprocess, llm_task, llm_target_language, llm_api_base_url, llm_api_key, llm_model, llm_prompt,
        llm_timeout, llm_batch_size,
        progress=gr.Progress(),
    ):
        files, text, vtt = ui.perform_extra(
            languageName, urlData, singleFile, whisper_file,
            highlight_words, alignment,
            diarization, diarization_backend, diarization_speakers, diarization_min_speakers, diarization_max_speakers,
            include_speaker_in_subtitles,
            llm_postprocess, llm_task, llm_target_language, llm_api_base_url, llm_api_key, llm_model, llm_prompt,
            llm_timeout, llm_batch_size,
            progress=progress,
        )
        return files, text, vtt, ui.format_last_stats_md(ui_lang), ui.format_dashboard_md(ui_lang)

    theme = gr.themes.Soft(primary_hue="amber", neutral_hue="slate")

    with gr.Blocks(title="🐻 📊 Bear Whisper", theme=theme, js=INIT_THEME_JS, css=CUSTOM_CSS) as demo:
        with gr.Row(elem_classes=["bw-topbar"]):
            with gr.Column(scale=6):
                header_md = gr.Markdown(_header_markdown("中文", app_config))
            with gr.Column(scale=4):
                with gr.Row():
                    ui_lang = gr.Radio(
                        choices=UI_LANGUAGES,
                        value="中文",
                        label=tr("zh", "lang_label"),
                        interactive=True,
                    )
                    color_theme_dd = gr.Dropdown(
                        choices=get_color_theme_choices("中文"),
                        value="bear-amber",
                        label=tr("zh", "color_theme_label"),
                        interactive=True,
                    )
                theme_btn = gr.Button(tr("zh", "theme_btn"), variant="secondary")

        theme_btn.click(fn=None, inputs=None, outputs=None, js=TOGGLE_THEME_JS)
        color_theme_dd.change(fn=None, inputs=[color_theme_dd], outputs=None, js=APPLY_COLOR_THEME_JS)

        with gr.Tabs():
            # ==================== Tab 1: Quick Transcribe ====================
            with gr.Tab(tr("zh", "tab_simple")) as tab_simple:
                with gr.Row():
                    simple_preset = gr.Dropdown(
                        choices=preset_choices,
                        value=DEFAULT_PRESET_NAME,
                        label=tr("zh", "simple_preset_label"),
                    )
                simple_preset_desc = gr.Markdown(initial_preset_desc)

                with gr.Accordion("💾 管理自定义预设 / Custom Presets", open=False):
                    with gr.Row():
                        simple_preset_new_name = gr.Textbox(
                            label=tr("zh", "preset_name_label"),
                            placeholder="如：英剧双语字幕（复制时留空自动命名为 xxx - 副本）",
                        )
                        simple_preset_new_desc = gr.Textbox(
                            label=tr("zh", "preset_desc_label"),
                            placeholder="记录适用场景，如：Parakeet + DeepSeek 双语",
                        )
                    with gr.Row():
                        simple_preset_save_btn = gr.Button(tr("zh", "preset_save_simple"), variant="primary")
                        simple_preset_copy_btn = gr.Button(tr("zh", "preset_copy"))
                        simple_preset_del_btn = gr.Button(tr("zh", "preset_del"))
                    simple_preset_status = gr.Markdown("")

                with gr.Row():
                    with gr.Column(scale=5):
                        simple_files = gr.File(label=tr("zh", "files_label"), file_count="multiple")
                        simple_url = gr.Textbox(label=tr("zh", "url_label"), placeholder="https://...")
                        simple_mic = gr.Audio(sources=["microphone"], type="filepath", label=tr("zh", "mic_label"))

                        with gr.Row():
                            simple_model = gr.Dropdown(
                                choices=whisper_models,
                                value=app_config.default_model_name,
                                label=tr("zh", "model_label"),
                                info=tr("zh", "model_info"),
                            )
                            simple_lang = gr.Dropdown(
                                choices=language_choices,
                                value=default_lang_value,
                                label=tr("zh", "audio_lang_label"),
                                info=tr("zh", "audio_lang_info"),
                            )
                            simple_task = gr.Dropdown(
                                choices=["transcribe", "translate"],
                                value=app_config.task,
                                label=tr("zh", "task_label"),
                                info=tr("zh", "task_info"),
                            )

                        with gr.Accordion("✂️ 人声分离与 VAD 分段 / Vocal Isolation & VAD", open=True):
                            simple_vocal = gr.Dropdown(
                                choices=VOCAL_ISOLATION_VALUES,
                                value=app_config.vocal_isolation,
                                label=tr("zh", "vocal_label"),
                                info=tr("zh", "vocal_info"),
                                interactive=has_vocal_isolation_libs,
                            )
                            with gr.Row():
                                simple_vad = gr.Dropdown(
                                    choices=VAD_CHOICES,
                                    value=app_config.default_vad,
                                    label=tr("zh", "vad_label"),
                                    info=tr("zh", "vad_info"),
                                )
                                simple_merge_win = gr.Number(label=tr("zh", "merge_win_label"), precision=0, value=app_config.vad_merge_window)
                                simple_max_merge = gr.Number(label=tr("zh", "max_merge_label"), precision=0, value=app_config.vad_max_merge_size)

                        with gr.Accordion("🎯 时间轴对齐、说话人分离与 LLM 校对 / Alignment, Diarization & LLM", open=False):
                            with gr.Row():
                                simple_word_ts = gr.Checkbox(label=tr("zh", "word_ts_label"), value=app_config.word_timestamps)
                                simple_highlight = gr.Checkbox(label=tr("zh", "highlight_label"), value=app_config.highlight_words)
                            simple_alignment = gr.Dropdown(
                                choices=ALIGNMENT_VALUES,
                                value=app_config.alignment,
                                label=tr("zh", "alignment_label"),
                                info=tr("zh", "alignment_info"),
                                interactive=has_alignment_libs,
                            )
                            with gr.Row():
                                simple_diar = gr.Checkbox(label=tr("zh", "diar_label"), value=app_config.diarization, interactive=has_diarization_libs)
                                simple_diar_backend = gr.Dropdown(
                                    choices=DIARIZATION_BACKENDS,
                                    value=app_config.diarization_backend,
                                    label=tr("zh", "diar_backend_label"),
                                    info=tr("zh", "diar_backend_info"),
                                    interactive=has_diarization_libs,
                                )
                                simple_diar_spk = gr.Number(
                                    label=tr("zh", "diar_spk_label"),
                                    precision=0,
                                    value=app_config.diarization_speakers,
                                    interactive=has_diarization_libs,
                                )
                            simple_include_spk = gr.Checkbox(
                                label=tr("zh", "include_spk_label"),
                                value=app_config.include_speaker_in_subtitles,
                                interactive=has_diarization_libs,
                            )
                            simple_llm = gr.Checkbox(
                                label=tr("zh", "llm_simple_label"),
                                value=app_config.llm_postprocess,
                            )
                            with gr.Row():
                                simple_llm_task = gr.Dropdown(
                                    choices=LLM_TASK_VALUES,
                                    value=app_config.llm_task,
                                    label=tr("zh", "llm_task_label"),
                                    info=tr("zh", "llm_task_info"),
                                )
                                simple_llm_lang = gr.Dropdown(
                                    choices=LLM_TARGET_LANGUAGES,
                                    value=app_config.llm_target_language,
                                    label=tr("zh", "llm_lang_label"),
                                    allow_custom_value=True,
                                )

                        simple_submit = gr.Button(tr("zh", "submit_simple"), variant="primary")

                    with gr.Column(scale=5):
                        simple_out_stats = gr.Markdown(tr("zh", "out_stats_empty"), elem_classes=["bw-stats-card"])
                        simple_out_files = gr.File(label=tr("zh", "out_files_label"))
                        simple_out_text = gr.Textbox(label=tr("zh", "out_text_label"), lines=10)
                        simple_out_vtt = gr.Textbox(label=tr("zh", "out_vtt_label"), lines=12)

            # ==================== Tab 2: Full Advanced Settings ====================
            with gr.Tab(tr("zh", "tab_full")) as tab_full:
                with gr.Row():
                    full_preset = gr.Dropdown(
                        choices=preset_choices,
                        value=DEFAULT_PRESET_NAME,
                        label=tr("zh", "full_preset_label"),
                    )
                full_preset_desc = gr.Markdown(initial_preset_desc)

                with gr.Accordion("💾 管理自定义预设 / Custom Presets", open=False):
                    with gr.Row():
                        full_preset_new_name = gr.Textbox(
                            label=tr("zh", "preset_name_label"),
                            placeholder="如：带BGM日语动漫精翻（复制时留空自动命名）",
                        )
                        full_preset_new_desc = gr.Textbox(
                            label=tr("zh", "preset_desc_label"),
                            placeholder="记录适用场景与热词/模型说明",
                        )
                    with gr.Row():
                        full_preset_save_btn = gr.Button(tr("zh", "preset_save_full"), variant="primary")
                        full_preset_copy_btn = gr.Button(tr("zh", "preset_copy"))
                        full_preset_del_btn = gr.Button(tr("zh", "preset_del"))
                    full_preset_status = gr.Markdown("")

                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Accordion("1. 音视频输入与识别模型 / Input & Model", open=True):
                            full_files = gr.File(label=tr("zh", "files_label"), file_count="multiple")
                            full_url = gr.Textbox(label=tr("zh", "url_label"), placeholder="https://...")
                            full_mic = gr.Audio(sources=["microphone"], type="filepath", label=tr("zh", "mic_label"))
                            with gr.Row():
                                full_model = gr.Dropdown(choices=whisper_models, value=app_config.default_model_name, label=tr("zh", "model_label"))
                                full_lang = gr.Dropdown(choices=language_choices, value=default_lang_value, label=tr("zh", "audio_lang_label"))
                                full_task = gr.Dropdown(choices=["transcribe", "translate"], value=app_config.task, label=tr("zh", "task_label"))

                        with gr.Accordion("2. 人声分离与 VAD 分段 / Vocal Isolation & VAD", open=True):
                            full_vocal = gr.Dropdown(
                                choices=VOCAL_ISOLATION_VALUES,
                                value=app_config.vocal_isolation,
                                label=tr("zh", "vocal_label"),
                                interactive=has_vocal_isolation_libs,
                            )
                            with gr.Row():
                                full_vad = gr.Dropdown(choices=VAD_CHOICES, value=app_config.default_vad, label=tr("zh", "vad_label"))
                                full_merge_win = gr.Number(label=tr("zh", "merge_win_label"), precision=0, value=app_config.vad_merge_window)
                                full_max_merge = gr.Number(label=tr("zh", "max_merge_label"), precision=0, value=app_config.vad_max_merge_size)
                            with gr.Row():
                                full_padding = gr.Number(label="分段留白 Padding (s)", precision=None, value=app_config.vad_padding)
                                full_prompt_win = gr.Number(label="上下文滑窗 Prompt Window (s)", precision=None, value=app_config.vad_prompt_window)
                                full_prompt_mode = gr.Dropdown(
                                    choices=VAD_INITIAL_PROMPT_MODE_VALUES,
                                    value=app_config.vad_initial_prompt_mode.strip() if app_config.vad_initial_prompt_mode else VAD_INITIAL_PROMPT_MODE_VALUES[1],
                                    label="初始提示词模式 / Prompt Mode",
                                )

                        with gr.Accordion("3. 词级时间戳与强制对齐 / Word Timestamps & MMS-FA", open=False):
                            with gr.Row():
                                full_word_ts = gr.Checkbox(label=tr("zh", "word_ts_label"), value=app_config.word_timestamps)
                                full_highlight = gr.Checkbox(label=tr("zh", "highlight_label"), value=app_config.highlight_words)
                            full_alignment = gr.Dropdown(
                                choices=ALIGNMENT_VALUES,
                                value=app_config.alignment,
                                label=tr("zh", "alignment_label"),
                                interactive=has_alignment_libs,
                            )
                            with gr.Row():
                                full_prepend_punc = gr.Textbox(label="向前合并标点 / Prepend Punctuations", value=app_config.prepend_punctuations)
                                full_append_punc = gr.Textbox(label="向后合并标点 / Append Punctuations", value=app_config.append_punctuations)

                        with gr.Accordion("4. 热词、提示词与解码抗幻觉 / Hotwords & Decoding", open=False):
                            full_hotwords = gr.Textbox(
                                label="热词 / Hotwords (Faster-Whisper & Qwen3-ASR)",
                                value=app_config.hotwords or "",
                                placeholder="例如：Bear Whisper, RoFormer, 术语名",
                            )
                            full_initial_prompt = gr.Textbox(
                                label="初始提示词 / Initial Prompt",
                                value=app_config.initial_prompt or "",
                                lines=2,
                            )
                            with gr.Row():
                                full_temp = gr.Number(label="Temperature", value=app_config.temperature)
                                full_best_of = gr.Number(label="Best Of", value=app_config.best_of, precision=0)
                                full_beam_size = gr.Number(label="Beam Size", value=app_config.beam_size, precision=0)
                            with gr.Row():
                                full_patience = gr.Number(label="Patience", value=app_config.patience)
                                full_len_penalty = gr.Number(label="Length Penalty", value=app_config.length_penalty)
                                full_suppress = gr.Textbox(label="Suppress Tokens", value=app_config.suppress_tokens)
                            with gr.Row():
                                full_cond_prev = gr.Checkbox(label="关联上文 / Condition on previous text", value=app_config.condition_on_previous_text)
                                full_fp16 = gr.Checkbox(label="FP16", value=app_config.fp16)
                            with gr.Row():
                                full_temp_inc = gr.Number(label="Temp Fallback Increment", value=app_config.temperature_increment_on_fallback)
                                full_comp_ratio = gr.Number(label="Compression Ratio Threshold", value=app_config.compression_ratio_threshold)
                                full_logprob = gr.Number(label="Logprob Threshold", value=app_config.logprob_threshold)
                                full_no_speech = gr.Number(label="No Speech Threshold", value=app_config.no_speech_threshold)
                            with gr.Row():
                                full_halluc_sil = gr.Number(
                                    label="静音幻觉跳过 / Hallucination Silence (s)",
                                    value=app_config.hallucination_silence_threshold,
                                )
                                full_rep_pen = gr.Number(label="复读惩罚 / Repetition Penalty", value=app_config.repetition_penalty)
                                full_ngram = gr.Number(label="禁止重复 N-gram / No Repeat N-gram", value=app_config.no_repeat_ngram_size, precision=0)

                        with gr.Accordion("5. 说话人分离 / Speaker Diarization", open=False):
                            with gr.Row():
                                full_diar = gr.Checkbox(label=tr("zh", "diar_label"), value=app_config.diarization, interactive=has_diarization_libs)
                                full_diar_backend = gr.Dropdown(
                                    choices=DIARIZATION_BACKENDS,
                                    value=app_config.diarization_backend,
                                    label=tr("zh", "diar_backend_label"),
                                    interactive=has_diarization_libs,
                                )
                            with gr.Row():
                                full_diar_spk = gr.Number(label=tr("zh", "diar_spk_label"), precision=0, value=app_config.diarization_speakers, interactive=has_diarization_libs)
                                full_diar_min = gr.Number(label="最少人数 / Min", precision=0, value=app_config.diarization_min_speakers, interactive=has_diarization_libs)
                                full_diar_max = gr.Number(label="最多人数 / Max", precision=0, value=app_config.diarization_max_speakers, interactive=has_diarization_libs)
                            full_include_spk = gr.Checkbox(
                                label=tr("zh", "include_spk_label"),
                                value=app_config.include_speaker_in_subtitles,
                                interactive=has_diarization_libs,
                            )

                        with gr.Accordion("6. 自定义 LLM API 校对 / 翻译 / 清理幻觉", open=False):
                            full_llm_en = gr.Checkbox(label=tr("zh", "llm_full_label"), value=app_config.llm_postprocess)
                            with gr.Row():
                                full_llm_task = gr.Dropdown(
                                    choices=LLM_TASK_VALUES,
                                    value=app_config.llm_task,
                                    label=tr("zh", "llm_task_label"),
                                    info=tr("zh", "llm_task_info"),
                                )
                                full_llm_lang = gr.Dropdown(
                                    choices=LLM_TARGET_LANGUAGES,
                                    value=app_config.llm_target_language,
                                    label=tr("zh", "llm_lang_label"),
                                    allow_custom_value=True,
                                )
                            full_llm_url = gr.Textbox(label=tr("zh", "llm_url_label"), value=app_config.llm_api_base_url or "")
                            with gr.Row():
                                full_llm_key = gr.Textbox(label=tr("zh", "llm_key_label"), value="", type="password")
                                full_llm_model = gr.Textbox(label=tr("zh", "llm_model_label"), value=app_config.llm_model or "gpt-4o-mini")
                            full_llm_prompt = gr.Textbox(label=tr("zh", "llm_prompt_label"), value=app_config.llm_prompt or "", lines=2)
                            with gr.Row():
                                full_llm_timeout = gr.Number(label=tr("zh", "llm_timeout_label"), value=app_config.llm_timeout)
                                full_llm_batch = gr.Number(label=tr("zh", "llm_batch_label"), precision=0, value=app_config.llm_batch_size)

                        full_submit = gr.Button(tr("zh", "submit_full"), variant="primary")

                    with gr.Column(scale=5):
                        full_out_stats = gr.Markdown(tr("zh", "out_stats_empty"), elem_classes=["bw-stats-card"])
                        full_out_files = gr.File(label=tr("zh", "out_files_label"))
                        full_out_text = gr.Textbox(label=tr("zh", "out_text_label"), lines=10)
                        full_out_vtt = gr.Textbox(label=tr("zh", "out_vtt_label"), lines=12)

            # ==================== Tab 3: Subtitle Post-Processing ====================
            with gr.Tab(tr("zh", "tab_extra")) as tab_extra:
                extra_intro_md = gr.Markdown(tr("zh", "extra_intro"))
                with gr.Row():
                    with gr.Column(scale=5):
                        extra_lang = gr.Dropdown(choices=language_choices, value=default_lang_value, label=tr("zh", "audio_lang_label"))
                        extra_url = gr.Textbox(label=tr("zh", "url_label"), placeholder="https://...")
                        extra_audio = gr.File(label=tr("zh", "extra_audio_label"), file_count="single")
                        extra_sub = gr.File(label=tr("zh", "extra_sub_label"), file_count="single")

                        with gr.Row():
                            extra_highlight = gr.Checkbox(label=tr("zh", "highlight_label"), value=app_config.highlight_words)
                            extra_alignment = gr.Dropdown(
                                choices=ALIGNMENT_VALUES,
                                value=app_config.alignment,
                                label=tr("zh", "alignment_label"),
                                interactive=has_alignment_libs,
                            )

                        with gr.Accordion("说话人分离设置 / Speaker Diarization", open=False):
                            with gr.Row():
                                extra_diar = gr.Checkbox(label=tr("zh", "diar_label"), value=app_config.diarization, interactive=has_diarization_libs)
                                extra_diar_backend = gr.Dropdown(
                                    choices=DIARIZATION_BACKENDS,
                                    value=app_config.diarization_backend,
                                    label=tr("zh", "diar_backend_label"),
                                    interactive=has_diarization_libs,
                                )
                            with gr.Row():
                                extra_diar_spk = gr.Number(label=tr("zh", "diar_spk_label"), precision=0, value=app_config.diarization_speakers, interactive=has_diarization_libs)
                                extra_diar_min = gr.Number(label="最少人数 / Min", precision=0, value=app_config.diarization_min_speakers, interactive=has_diarization_libs)
                                extra_diar_max = gr.Number(label="最多人数 / Max", precision=0, value=app_config.diarization_max_speakers, interactive=has_diarization_libs)
                            extra_include_spk = gr.Checkbox(
                                label=tr("zh", "include_spk_label"),
                                value=app_config.include_speaker_in_subtitles,
                                interactive=has_diarization_libs,
                            )

                        with gr.Accordion("自定义 LLM API 校对 / 翻译 / 清理幻觉", open=True):
                            extra_llm_en = gr.Checkbox(label=tr("zh", "llm_full_label"), value=app_config.llm_postprocess)
                            with gr.Row():
                                extra_llm_task = gr.Dropdown(
                                    choices=LLM_TASK_VALUES,
                                    value=app_config.llm_task,
                                    label=tr("zh", "llm_task_label"),
                                    info=tr("zh", "llm_task_info"),
                                )
                                extra_llm_lang = gr.Dropdown(
                                    choices=LLM_TARGET_LANGUAGES,
                                    value=app_config.llm_target_language,
                                    label=tr("zh", "llm_lang_label"),
                                    allow_custom_value=True,
                                )
                            extra_llm_url = gr.Textbox(label=tr("zh", "llm_url_label"), value=app_config.llm_api_base_url or "")
                            with gr.Row():
                                extra_llm_key = gr.Textbox(label=tr("zh", "llm_key_label"), value="", type="password")
                                extra_llm_model = gr.Textbox(label=tr("zh", "llm_model_label"), value=app_config.llm_model or "gpt-4o-mini")
                            extra_llm_prompt = gr.Textbox(label=tr("zh", "llm_prompt_label"), value=app_config.llm_prompt or "", lines=2)
                            with gr.Row():
                                extra_llm_timeout = gr.Number(label=tr("zh", "llm_timeout_label"), value=app_config.llm_timeout)
                                extra_llm_batch = gr.Number(label=tr("zh", "llm_batch_label"), precision=0, value=app_config.llm_batch_size)

                        extra_submit = gr.Button(tr("zh", "submit_extra"), variant="primary")

                    with gr.Column(scale=5):
                        extra_out_stats = gr.Markdown(tr("zh", "out_stats_empty"), elem_classes=["bw-stats-card"])
                        extra_out_files = gr.File(label=tr("zh", "out_files_label"))
                        extra_out_text = gr.Textbox(label=tr("zh", "out_text_label"), lines=10)
                        extra_out_vtt = gr.Textbox(label=tr("zh", "out_vtt_label"), lines=12)

            # ==================== Tab 4: 📊 Stats & Hardware Dashboard ====================
            with gr.Tab(tr("zh", "tab_stats")) as tab_stats:
                stats_intro_md = gr.Markdown(tr("zh", "stats_intro"))
                with gr.Row():
                    stats_refresh_btn = gr.Button(tr("zh", "stats_refresh_btn"), variant="primary")
                    stats_clear_btn = gr.Button(tr("zh", "stats_clear_btn"), variant="secondary")
                stats_dashboard_md = gr.Markdown(ui.format_dashboard_md("中文"))

        # Wire preset selection
        simple_preset.change(
            fn=_apply_simple_preset,
            inputs=[simple_preset, ui_lang],
            outputs=[
                simple_preset_desc,
                simple_model, simple_lang, simple_task, simple_vocal, simple_vad, simple_merge_win, simple_max_merge,
                simple_word_ts, simple_highlight, simple_alignment,
                simple_diar, simple_diar_backend, simple_diar_spk, simple_include_spk,
                simple_llm, simple_llm_task, simple_llm_lang,
            ],
        )

        full_preset.change(
            fn=_apply_full_preset,
            inputs=[full_preset, ui_lang],
            outputs=[
                full_preset_desc,
                full_model, full_lang, full_task, full_vocal, full_vad, full_merge_win, full_max_merge,
                full_padding, full_prompt_win, full_prompt_mode,
                full_word_ts, full_highlight, full_alignment,
                full_initial_prompt, full_hotwords, full_temp, full_beam_size, full_cond_prev,
                full_halluc_sil, full_rep_pen, full_ngram,
                full_diar, full_diar_backend, full_diar_spk, full_diar_min, full_diar_max, full_include_spk,
                full_llm_en, full_llm_task, full_llm_lang, full_llm_url, full_llm_model, full_llm_prompt,
                full_llm_timeout, full_llm_batch,
            ],
        )

        # Wire submit actions (also updating live 📊 stats card and 📊 dashboard)
        simple_submit.click(
            fn=_run_simple_with_stats,
            inputs=[
                ui_lang,
                simple_model, simple_lang, simple_url, simple_files, simple_mic, simple_task,
                simple_vocal, simple_vad, simple_merge_win, simple_max_merge,
                simple_word_ts, simple_highlight, simple_alignment,
                simple_diar, simple_diar_backend, simple_diar_spk, simple_include_spk,
                simple_llm, simple_llm_task, simple_llm_lang,
            ],
            outputs=[simple_out_files, simple_out_text, simple_out_vtt, simple_out_stats, stats_dashboard_md],
        )

        full_submit.click(
            fn=_run_full_with_stats,
            inputs=[
                ui_lang,
                full_model, full_lang, full_url, full_files, full_mic, full_task,
                full_vocal, full_vad, full_merge_win, full_max_merge, full_padding, full_prompt_win, full_prompt_mode,
                full_word_ts, full_highlight, full_alignment, full_prepend_punc, full_append_punc,
                full_initial_prompt, full_hotwords, full_temp, full_best_of, full_beam_size, full_patience, full_len_penalty, full_suppress,
                full_cond_prev, full_fp16, full_temp_inc, full_comp_ratio, full_logprob, full_no_speech,
                full_halluc_sil, full_rep_pen, full_ngram,
                full_diar, full_diar_backend, full_diar_spk, full_diar_min, full_diar_max, full_include_spk,
                full_llm_en, full_llm_task, full_llm_lang, full_llm_url, full_llm_key, full_llm_model, full_llm_prompt,
                full_llm_timeout, full_llm_batch,
            ],
            outputs=[full_out_files, full_out_text, full_out_vtt, full_out_stats, stats_dashboard_md],
        )

        extra_submit.click(
            fn=_run_extra_with_stats,
            inputs=[
                ui_lang,
                extra_lang, extra_url, extra_audio, extra_sub,
                extra_highlight, extra_alignment,
                extra_diar, extra_diar_backend, extra_diar_spk, extra_diar_min, extra_diar_max, extra_include_spk,
                extra_llm_en, extra_llm_task, extra_llm_lang, extra_llm_url, extra_llm_key, extra_llm_model, extra_llm_prompt,
                extra_llm_timeout, extra_llm_batch,
            ],
            outputs=[extra_out_files, extra_out_text, extra_out_vtt, extra_out_stats, stats_dashboard_md],
        )

        # Wire custom preset CRUD
        simple_preset_save_btn.click(
            fn=_save_simple_custom_preset,
            inputs=[
                ui_lang, simple_preset, simple_preset_new_name, simple_preset_new_desc,
                simple_model, simple_lang, simple_task, simple_vocal, simple_vad, simple_merge_win, simple_max_merge,
                simple_word_ts, simple_highlight, simple_alignment,
                simple_diar, simple_diar_backend, simple_diar_spk, simple_include_spk,
                simple_llm, simple_llm_task, simple_llm_lang,
            ],
            outputs=[simple_preset, full_preset, simple_preset_desc, simple_preset_status],
        )
        simple_preset_copy_btn.click(
            fn=lambda lang_ui, cur, name, desc: _copy_preset_handler(lang_ui, cur, name, desc, is_full_tab=False),
            inputs=[ui_lang, simple_preset, simple_preset_new_name, simple_preset_new_desc],
            outputs=[simple_preset, full_preset, simple_preset_desc, simple_preset_status],
        )
        simple_preset_del_btn.click(
            fn=lambda lang_ui, cur: _delete_preset_handler(lang_ui, cur, is_full_tab=False),
            inputs=[ui_lang, simple_preset],
            outputs=[simple_preset, full_preset, simple_preset_desc, simple_preset_status],
        )

        full_preset_save_btn.click(
            fn=_save_full_custom_preset,
            inputs=[
                ui_lang, full_preset, full_preset_new_name, full_preset_new_desc,
                full_model, full_lang, full_task, full_vocal, full_vad, full_merge_win, full_max_merge,
                full_padding, full_prompt_win, full_prompt_mode,
                full_word_ts, full_highlight, full_alignment,
                full_initial_prompt, full_hotwords, full_temp, full_beam_size, full_cond_prev,
                full_halluc_sil, full_rep_pen, full_ngram,
                full_diar, full_diar_backend, full_diar_spk, full_diar_min, full_diar_max, full_include_spk,
                full_llm_en, full_llm_task, full_llm_lang, full_llm_url, full_llm_model, full_llm_prompt,
                full_llm_timeout, full_llm_batch,
            ],
            outputs=[simple_preset, full_preset, full_preset_desc, full_preset_status],
        )
        full_preset_copy_btn.click(
            fn=lambda lang_ui, cur, name, desc: _copy_preset_handler(lang_ui, cur, name, desc, is_full_tab=True),
            inputs=[ui_lang, full_preset, full_preset_new_name, full_preset_new_desc],
            outputs=[simple_preset, full_preset, full_preset_desc, full_preset_status],
        )
        full_preset_del_btn.click(
            fn=lambda lang_ui, cur: _delete_preset_handler(lang_ui, cur, is_full_tab=True),
            inputs=[ui_lang, full_preset],
            outputs=[simple_preset, full_preset, full_preset_desc, full_preset_status],
        )

        # Wire 📊 dashboard refresh & clear
        stats_refresh_btn.click(
            fn=lambda lang: ui.format_dashboard_md(lang),
            inputs=[ui_lang],
            outputs=[stats_dashboard_md],
        )

        def _clear_stats(lang):
            ui.session_stats.clear()
            ui.last_run_stats = None
            return ui.format_dashboard_md(lang), tr(lang, "out_stats_empty"), tr(lang, "out_stats_empty"), tr(lang, "out_stats_empty")

        stats_clear_btn.click(
            fn=_clear_stats,
            inputs=[ui_lang],
            outputs=[stats_dashboard_md, simple_out_stats, full_out_stats, extra_out_stats],
        )

        # Wire live bilingual UI switching (中文 <-> English)
        def _switch_ui_language(lang: str, cur_simple_preset: str, cur_full_preset: str, cur_color_theme: str):
            localized_presets = get_preset_choices(lang)
            localized_langs = _lang_choices(lang)
            simple_desc, _ = resolve_preset_values(cur_simple_preset, app_config, whisper_models, ui_lang=lang)
            full_desc, _ = resolve_preset_values(cur_full_preset, app_config, whisper_models, ui_lang=lang)
            return (
                _header_markdown(lang, app_config),
                gr.update(choices=get_color_theme_choices(lang), value=cur_color_theme, label=tr(lang, "color_theme_label")),
                gr.update(value=tr(lang, "theme_btn")),
                gr.update(label=tr(lang, "tab_simple")),
                gr.update(label=tr(lang, "tab_full")),
                gr.update(label=tr(lang, "tab_extra")),
                gr.update(label=tr(lang, "tab_stats")),
                # Tab 1
                gr.update(choices=localized_presets, value=cur_simple_preset, label=tr(lang, "simple_preset_label")),
                simple_desc,
                gr.update(label=tr(lang, "preset_name_label")),
                gr.update(label=tr(lang, "preset_desc_label")),
                gr.update(value=tr(lang, "preset_save_simple")),
                gr.update(value=tr(lang, "preset_copy")),
                gr.update(value=tr(lang, "preset_del")),
                gr.update(label=tr(lang, "files_label")),
                gr.update(label=tr(lang, "url_label")),
                gr.update(label=tr(lang, "mic_label")),
                gr.update(label=tr(lang, "model_label"), info=tr(lang, "model_info")),
                gr.update(choices=localized_langs, label=tr(lang, "audio_lang_label"), info=tr(lang, "audio_lang_info")),
                gr.update(label=tr(lang, "task_label"), info=tr(lang, "task_info")),
                gr.update(label=tr(lang, "vocal_label"), info=tr(lang, "vocal_info")),
                gr.update(label=tr(lang, "vad_label"), info=tr(lang, "vad_info")),
                gr.update(label=tr(lang, "merge_win_label")),
                gr.update(label=tr(lang, "max_merge_label")),
                gr.update(label=tr(lang, "word_ts_label")),
                gr.update(label=tr(lang, "highlight_label")),
                gr.update(label=tr(lang, "alignment_label"), info=tr(lang, "alignment_info")),
                gr.update(label=tr(lang, "diar_label")),
                gr.update(label=tr(lang, "diar_backend_label"), info=tr(lang, "diar_backend_info")),
                gr.update(label=tr(lang, "diar_spk_label")),
                gr.update(label=tr(lang, "include_spk_label")),
                gr.update(label=tr(lang, "llm_simple_label")),
                gr.update(label=tr(lang, "llm_task_label"), info=tr(lang, "llm_task_info")),
                gr.update(label=tr(lang, "llm_lang_label")),
                gr.update(value=tr(lang, "submit_simple")),
                gr.update(label=tr(lang, "out_files_label")),
                gr.update(label=tr(lang, "out_text_label")),
                gr.update(label=tr(lang, "out_vtt_label")),
                ui.format_last_stats_md(lang),
                # Tab 2
                gr.update(choices=localized_presets, value=cur_full_preset, label=tr(lang, "full_preset_label")),
                full_desc,
                gr.update(label=tr(lang, "preset_name_label")),
                gr.update(label=tr(lang, "preset_desc_label")),
                gr.update(value=tr(lang, "preset_save_full")),
                gr.update(value=tr(lang, "preset_copy")),
                gr.update(value=tr(lang, "preset_del")),
                gr.update(label=tr(lang, "files_label")),
                gr.update(label=tr(lang, "url_label")),
                gr.update(label=tr(lang, "mic_label")),
                gr.update(label=tr(lang, "model_label")),
                gr.update(choices=localized_langs, label=tr(lang, "audio_lang_label")),
                gr.update(label=tr(lang, "task_label")),
                gr.update(label=tr(lang, "llm_full_label")),
                gr.update(label=tr(lang, "llm_timeout_label")),
                gr.update(label=tr(lang, "llm_batch_label")),
                gr.update(value=tr(lang, "submit_full")),
                gr.update(label=tr(lang, "out_files_label")),
                gr.update(label=tr(lang, "out_text_label")),
                gr.update(label=tr(lang, "out_vtt_label")),
                ui.format_last_stats_md(lang),
                # Tab 3
                tr(lang, "extra_intro"),
                gr.update(choices=localized_langs, label=tr(lang, "audio_lang_label")),
                gr.update(label=tr(lang, "url_label")),
                gr.update(label=tr(lang, "extra_audio_label")),
                gr.update(label=tr(lang, "extra_sub_label")),
                gr.update(label=tr(lang, "llm_timeout_label")),
                gr.update(label=tr(lang, "llm_batch_label")),
                gr.update(value=tr(lang, "submit_extra")),
                gr.update(label=tr(lang, "out_files_label")),
                gr.update(label=tr(lang, "out_text_label")),
                gr.update(label=tr(lang, "out_vtt_label")),
                ui.format_last_stats_md(lang),
                # Tab 4
                tr(lang, "stats_intro"),
                gr.update(value=tr(lang, "stats_refresh_btn")),
                gr.update(value=tr(lang, "stats_clear_btn")),
                ui.format_dashboard_md(lang),
            )

        ui_lang.change(
            fn=_switch_ui_language,
            inputs=[ui_lang, simple_preset, full_preset, color_theme_dd],
            outputs=[
                header_md, color_theme_dd, theme_btn, tab_simple, tab_full, tab_extra, tab_stats,
                # Tab 1
                simple_preset, simple_preset_desc, simple_preset_new_name, simple_preset_new_desc,
                simple_preset_save_btn, simple_preset_copy_btn, simple_preset_del_btn,
                simple_files, simple_url, simple_mic, simple_model, simple_lang, simple_task,
                simple_vocal, simple_vad, simple_merge_win, simple_max_merge,
                simple_word_ts, simple_highlight, simple_alignment,
                simple_diar, simple_diar_backend, simple_diar_spk, simple_include_spk,
                simple_llm, simple_llm_task, simple_llm_lang,
                simple_submit, simple_out_files, simple_out_text, simple_out_vtt, simple_out_stats,
                # Tab 2
                full_preset, full_preset_desc, full_preset_new_name, full_preset_new_desc,
                full_preset_save_btn, full_preset_copy_btn, full_preset_del_btn,
                full_files, full_url, full_mic, full_model, full_lang, full_task,
                full_llm_en, full_llm_timeout, full_llm_batch,
                full_submit, full_out_files, full_out_text, full_out_vtt, full_out_stats,
                # Tab 3
                extra_intro_md, extra_lang, extra_url, extra_audio, extra_sub,
                extra_llm_timeout, extra_llm_batch,
                extra_submit, extra_out_files, extra_out_text, extra_out_vtt, extra_out_stats,
                # Tab 4
                stats_intro_md, stats_refresh_btn, stats_clear_btn, stats_dashboard_md,
            ],
        )

    return demo, is_queue_mode
