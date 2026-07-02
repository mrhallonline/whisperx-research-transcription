"""In-notebook widget UI for transcription notebooks."""

from __future__ import annotations

import os
from typing import Any, Callable

import ipywidgets as widgets
from dotenv import load_dotenv
from IPython.display import Markdown, display

from transcription.config import (
    DEFAULT_EXTENSIONS,
    LANGUAGE_CHOICES,
    OUTPUT_FORMATS,
    WHISPER_MODELS,
    get_chinese_settings,
    get_whisper_settings,
    load_config,
    save_config,
    update_from_ui_values,
)
from transcription.device import detect_device
from transcription.exports import find_audio_files
from transcription.merge import process_existing_csv
from transcription.pipeline_chinese import run_chinese_batch
from transcription.pipeline_whisperx import run_batch
from transcription.setup_check import run_setup_check

try:
    from ipyfilechooser import FileChooser
except ImportError:  # pragma: no cover
    FileChooser = None


RunCallback = Callable[[dict[str, Any]], None]


def _folder_picker(title: str, initial_path: str = "") -> widgets.Widget:
    if FileChooser is not None:
        chooser = FileChooser(
            path=initial_path or os.getcwd(),
            title=title,
            show_hidden=False,
            select_default=True,
            use_dir_icons=True,
        )
        chooser.filter_pattern = None
        return chooser

    text = widgets.Text(value=initial_path, description="Path", layout=widgets.Layout(width="95%"))
    button = widgets.Button(description="Browse", button_style="info")
    output = widgets.Output()

    def on_click(_):
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(title=title)
            root.destroy()
            if selected:
                text.value = selected
        except Exception as exc:
            with output:
                output.clear_output()
                print(f"Could not open folder picker: {exc}")

    button.on_click(on_click)
    return widgets.VBox([widgets.HTML(f"<b>{title}</b>"), widgets.HBox([text, button]), output])


def _get_path(widget: widgets.Widget) -> str:
    if FileChooser is not None and hasattr(widget, "selected_path"):
        return widget.selected_path or ""
    if hasattr(widget, "children") and widget.children:
        for child in widget.children:
            if isinstance(child, widgets.Text):
                return child.value.strip()
            if isinstance(child, widgets.HBox):
                for nested in child.children:
                    if isinstance(nested, widgets.Text):
                        return nested.value.strip()
    return ""


def build_whisper_ui() -> dict[str, Any]:
    """Build the control panel for notebook 1."""
    settings = get_whisper_settings()
    device_info = detect_device()

    header = widgets.HTML(
        "<h2>WhisperX Transcription Control Panel</h2>"
        "<p>Select folders and options below, run <b>Check my setup</b>, then click <b>Run transcription</b>.</p>"
    )

    input_picker = _folder_picker("Input folder (audio/video files)", settings["input_folder"])
    output_picker = _folder_picker("Output folder (transcripts)", settings["output_folder"])
    pseudonym_picker = _folder_picker("Optional pseudonyms CSV", settings["pseudonyms_file"])

    model_dropdown = widgets.Dropdown(options=WHISPER_MODELS, value=settings["model"], description="Model")
    language_dropdown = widgets.Dropdown(
        options=list(LANGUAGE_CHOICES.keys()),
        value=settings["language_label"],
        description="Language",
    )
    task_dropdown = widgets.Dropdown(
        options=["transcribe", "translate"],
        value=settings["task"],
        description="Task",
    )

    format_checks = {
        fmt: widgets.Checkbox(value=fmt in settings["output_formats"], description=fmt.upper())
        for fmt in OUTPUT_FORMATS
    }
    merge_checkbox = widgets.Checkbox(value=settings["merge_speaker_turns"], description="Merge speaker turns")
    overwrite_checkbox = widgets.Checkbox(value=settings["overwrite_existing"], description="Overwrite existing outputs")
    case_insensitive_checkbox = widgets.Checkbox(
        value=settings["case_insensitive_pseudonyms"],
        description="Case-insensitive pseudonyms",
    )

    min_speakers = widgets.Text(value=settings["min_speakers"], description="Min speakers")
    max_speakers = widgets.Text(value=settings["max_speakers"], description="Max speakers")

    batch_size = widgets.IntSlider(value=settings["batch_size"], min=1, max=32, step=1, description="Batch size")
    compute_type = widgets.Dropdown(
        options=["auto", "float16", "int8", "float32"],
        value=settings["compute_type"] if settings["compute_type"] in ["auto", "float16", "int8", "float32"] else "auto",
        description="Compute",
    )

    runtime_label = widgets.HTML(f"<b>Detected runtime:</b> {device_info.device_label}<br>{device_info.note or ''}")

    check_button = widgets.Button(description="Check my setup", button_style="warning", icon="check")
    run_button = widgets.Button(description="Run transcription", button_style="success", icon="play")
    merge_csv_button = widgets.Button(description="Merge existing CSVs", button_style="info", icon="refresh")

    progress = widgets.IntProgress(value=0, min=0, max=100, description="Progress", bar_style="info")
    status = widgets.HTML("")
    log_output = widgets.Output()

    advanced = widgets.Accordion(
        children=[widgets.VBox([batch_size, compute_type, case_insensitive_checkbox])],
        titles=("Advanced settings",),
    )
    advanced.selected_index = None

    controls = widgets.VBox(
        [
            header,
            runtime_label,
            widgets.HTML("<h3>Folders</h3>"),
            input_picker,
            output_picker,
            pseudonym_picker,
            widgets.HTML("<h3>Transcription settings</h3>"),
            model_dropdown,
            language_dropdown,
            task_dropdown,
            widgets.HBox([min_speakers, max_speakers]),
            widgets.HTML("<b>Output formats</b>"),
            widgets.HBox(list(format_checks.values())),
            merge_checkbox,
            overwrite_checkbox,
            advanced,
            widgets.HBox([check_button, run_button, merge_csv_button]),
            progress,
            status,
            log_output,
        ]
    )

    def collect_values() -> dict[str, Any]:
        language_label = language_dropdown.value
        language = LANGUAGE_CHOICES.get(language_label, "en")
        if language_label == "Auto-detect":
            language = "auto"
        return {
            "model": model_dropdown.value,
            "language_label": language_label,
            "language": language,
            "task": task_dropdown.value,
            "batch_size": batch_size.value,
            "compute_type": compute_type.value,
            "min_speakers": min_speakers.value.strip(),
            "max_speakers": max_speakers.value.strip(),
            "merge_speaker_turns": merge_checkbox.value,
            "overwrite_existing": overwrite_checkbox.value,
            "case_insensitive_pseudonyms": case_insensitive_checkbox.value,
            "input_folder": _get_path(input_picker),
            "output_folder": _get_path(output_picker),
            "pseudonyms_file": _get_path(pseudonym_picker),
            "extensions": DEFAULT_EXTENSIONS,
            "output_formats": [fmt for fmt, checkbox in format_checks.items() if checkbox.value],
        }

    def persist(values: dict[str, Any]) -> None:
        parser = load_config()
        update_from_ui_values(parser, values, notebook="whisper")
        save_config(parser)

    def on_check(_):
        values = collect_values()
        report = run_setup_check(
            input_folder=values["input_folder"],
            output_folder=values["output_folder"],
            pseudonyms_file=values["pseudonyms_file"] or None,
            notebook="whisper",
        )
        with log_output:
            log_output.clear_output()
            display(Markdown(report.to_markdown()))

    def on_run(_):
        load_dotenv()
        values = collect_values()
        persist(values)
        report = run_setup_check(
            input_folder=values["input_folder"],
            output_folder=values["output_folder"],
            pseudonyms_file=values["pseudonyms_file"] or None,
            notebook="whisper",
        )
        with log_output:
            log_output.clear_output()
            if not report.ok:
                display(Markdown(report.to_markdown()))
                return

            files = find_audio_files(values["input_folder"], values["extensions"])
            progress.max = max(len(files), 1)
            progress.value = 0
            status.value = f"Starting batch of {len(files)} file(s)..."

            def progress_callback(stage, index, total, message):
                progress.value = index
                status.value = f"[{stage}] ({index}/{total}) {message}"

            result = run_batch(values, progress_callback=progress_callback)
            lines = [
                f"Processed: {len(result.processed)}",
                f"Skipped: {len(result.skipped)}",
                f"Errors: {len(result.errors)}",
                f"Manifest: {result.manifest_path}",
            ]
            if result.errors:
                lines.append("")
                lines.append("Errors:")
                for item in result.errors:
                    lines.append(f"- {item['file']}: {item['error']}")
            status.value = "Run complete."
            display(Markdown("\n".join(f"- {line}" if not line.startswith("- ") else line for line in lines)))

    def on_merge_csvs(_):
        values = collect_values()
        input_folder = values["input_folder"]
        if not input_folder:
            status.value = "Choose an input folder first."
            return
        processed = 0
        with log_output:
            log_output.clear_output()
            for root, _, files in os.walk(input_folder):
                for filename in files:
                    if filename.endswith(".csv") and "-merged" not in filename and "_transcription" in filename:
                        path = os.path.join(root, filename)
                        outputs = process_existing_csv(path, output_formats=values["output_formats"])
                        print(f"Merged {path} -> {outputs}")
                        processed += 1
            print(f"Processed {processed} CSV file(s).")

    check_button.on_click(on_check)
    run_button.on_click(on_run)
    merge_csv_button.on_click(on_merge_csvs)
    display(controls)
    return {"controls": controls, "collect_values": collect_values}


def build_chinese_ui() -> dict[str, Any]:
    """Build the control panel for the Chinese notebook."""
    settings = get_chinese_settings()
    device_info = detect_device()

    header = widgets.HTML(
        "<h2>Chinese Transcription Control Panel</h2>"
        "<p>Transcribe Chinese audio/video with specialized models and optional English translation.</p>"
    )

    input_picker = _folder_picker("Input folder (Chinese audio/video)", settings["input_folder"])
    output_picker = _folder_picker("Output folder (bilingual transcripts)", settings["output_folder"])
    pseudonym_picker = _folder_picker("Optional pseudonyms CSV", settings["pseudonyms_file"])

    engine_dropdown = widgets.Dropdown(
        options=[
            ("FunASR Paraformer-large (recommended)", "funasr-paraformer"),
            ("FunASR SenseVoice-Small (fastest)", "funasr-sensevoice"),
            ("WhisperX Belle-whisper-large-v3-zh", "belle-whisper"),
        ],
        value=settings["engine"],
        description="Engine",
    )
    translate_checkbox = widgets.Checkbox(value=settings["translate_to_english"], description="Translate to English")
    opencc_dropdown = widgets.Dropdown(
        options=[
            ("Keep original script", "none"),
            ("Traditional → Simplified (t2s)", "t2s"),
            ("Simplified → Traditional (s2t)", "s2tw"),
        ],
        value=settings["opencc_profile"],
        description="Chinese script",
    )
    translation_model = widgets.Text(
        value=settings["translation_model"],
        description="MT model",
        layout=widgets.Layout(width="95%"),
    )

    format_checks = {
        fmt: widgets.Checkbox(value=fmt in settings["output_formats"], description=fmt.upper())
        for fmt in OUTPUT_FORMATS
    }
    merge_checkbox = widgets.Checkbox(value=settings["merge_speaker_turns"], description="Merge speaker turns")
    overwrite_checkbox = widgets.Checkbox(value=settings["overwrite_existing"], description="Overwrite existing outputs")
    case_insensitive_checkbox = widgets.Checkbox(
        value=settings["case_insensitive_pseudonyms"],
        description="Case-insensitive pseudonyms",
    )
    min_speakers = widgets.Text(value=settings["min_speakers"], description="Min speakers")
    max_speakers = widgets.Text(value=settings["max_speakers"], description="Max speakers")
    batch_size = widgets.IntSlider(value=settings["batch_size"], min=1, max=32, step=1, description="Batch size")
    compute_type = widgets.Dropdown(
        options=["auto", "float16", "int8", "float32"],
        value=settings["compute_type"] if settings["compute_type"] in ["auto", "float16", "int8", "float32"] else "auto",
        description="Compute",
    )

    runtime_label = widgets.HTML(f"<b>Detected runtime:</b> {device_info.device_label}<br>{device_info.note or ''}")
    check_button = widgets.Button(description="Check my setup", button_style="warning", icon="check")
    run_button = widgets.Button(description="Run Chinese transcription", button_style="success", icon="play")
    progress = widgets.IntProgress(value=0, min=0, max=100, description="Progress", bar_style="info")
    status = widgets.HTML("")
    log_output = widgets.Output()

    advanced = widgets.Accordion(
        children=[widgets.VBox([batch_size, compute_type, translation_model, case_insensitive_checkbox])],
        titles=("Advanced settings",),
    )
    advanced.selected_index = None

    controls = widgets.VBox(
        [
            header,
            runtime_label,
            widgets.HTML("<h3>Folders</h3>"),
            input_picker,
            output_picker,
            pseudonym_picker,
            widgets.HTML("<h3>Chinese settings</h3>"),
            engine_dropdown,
            translate_checkbox,
            opencc_dropdown,
            widgets.HBox([min_speakers, max_speakers]),
            widgets.HTML("<b>Output formats</b>"),
            widgets.HBox(list(format_checks.values())),
            merge_checkbox,
            overwrite_checkbox,
            advanced,
            widgets.HBox([check_button, run_button]),
            progress,
            status,
            log_output,
        ]
    )

    def collect_values() -> dict[str, Any]:
        return {
            "engine": engine_dropdown.value,
            "translate_to_english": translate_checkbox.value,
            "opencc_profile": opencc_dropdown.value,
            "translation_model": translation_model.value.strip(),
            "language": "zh",
            "language_label": "Chinese (zh)",
            "task": "transcribe",
            "batch_size": batch_size.value,
            "compute_type": compute_type.value,
            "min_speakers": min_speakers.value.strip(),
            "max_speakers": max_speakers.value.strip(),
            "merge_speaker_turns": merge_checkbox.value,
            "overwrite_existing": overwrite_checkbox.value,
            "case_insensitive_pseudonyms": case_insensitive_checkbox.value,
            "input_folder": _get_path(input_picker),
            "output_folder": _get_path(output_picker),
            "pseudonyms_file": _get_path(pseudonym_picker),
            "extensions": DEFAULT_EXTENSIONS,
            "output_formats": [fmt for fmt, checkbox in format_checks.items() if checkbox.value],
        }

    def persist(values: dict[str, Any]) -> None:
        parser = load_config()
        update_from_ui_values(parser, values, notebook="chinese")
        save_config(parser)

    def on_check(_):
        values = collect_values()
        report = run_setup_check(
            input_folder=values["input_folder"],
            output_folder=values["output_folder"],
            pseudonyms_file=values["pseudonyms_file"] or None,
            notebook="chinese",
            engine=values["engine"],
            translate_to_english=values["translate_to_english"],
        )
        with log_output:
            log_output.clear_output()
            display(Markdown(report.to_markdown()))

    def on_run(_):
        load_dotenv()
        values = collect_values()
        persist(values)
        report = run_setup_check(
            input_folder=values["input_folder"],
            output_folder=values["output_folder"],
            pseudonyms_file=values["pseudonyms_file"] or None,
            notebook="chinese",
            engine=values["engine"],
            translate_to_english=values["translate_to_english"],
        )
        with log_output:
            log_output.clear_output()
            if not report.ok:
                display(Markdown(report.to_markdown()))
                return

            files = find_audio_files(values["input_folder"], values["extensions"])
            progress.max = max(len(files), 1)
            progress.value = 0
            status.value = f"Starting batch of {len(files)} file(s)..."

            def progress_callback(stage, index, total, message):
                progress.value = index
                status.value = f"[{stage}] ({index}/{total}) {message}"

            result = run_chinese_batch(values, progress_callback=progress_callback)
            lines = [
                f"Processed: {len(result.processed)}",
                f"Skipped: {len(result.skipped)}",
                f"Errors: {len(result.errors)}",
                f"Manifest: {result.manifest_path}",
            ]
            if result.errors:
                lines.append("")
                lines.append("Errors:")
                for item in result.errors:
                    lines.append(f"- {item['file']}: {item['error']}")
            status.value = "Run complete."
            display(Markdown("\n".join(f"- {line}" if not line.startswith("- ") else line for line in lines)))

    check_button.on_click(on_check)
    run_button.on_click(on_run)
    display(controls)
    return {"controls": controls, "collect_values": collect_values}
