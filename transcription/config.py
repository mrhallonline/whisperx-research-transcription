"""Load and persist notebook settings via config.ini."""

from __future__ import annotations

import configparser
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.ini"

LANGUAGE_CHOICES = {
    "Auto-detect": None,
    "English (en)": "en",
    "Spanish (es)": "es",
    "French (fr)": "fr",
    "German (de)": "de",
    "Italian (it)": "it",
    "Portuguese (pt)": "pt",
    "Japanese (ja)": "ja",
    "Korean (ko)": "ko",
    "Chinese (zh)": "zh",
}

WHISPER_MODELS = ["large-v3", "large-v3-turbo", "medium", "small"]
DEFAULT_EXTENSIONS = [".mp4", ".wav", ".mp3", ".m4a", ".ogg"]
OUTPUT_FORMATS = ["csv", "txt", "json", "vtt", "srt", "docx"]


def _parser() -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.read_dict(
        {
            "whisper": {
                "device": "auto",
                "language": "en",
                "model": "large-v3",
                "task": "transcribe",
            },
            "processing": {
                "batch_size": "8",
                "compute_type": "auto",
                "min_speakers": "",
                "max_speakers": "",
                "merge_speaker_turns": "true",
                "overwrite_existing": "false",
                "case_insensitive_pseudonyms": "true",
            },
            "files": {
                "input_folder": "",
                "output_folder": "",
                "pseudonyms_file": "",
                "extensions": ", ".join(DEFAULT_EXTENSIONS),
                "output_formats": "csv, txt, json, vtt, srt, docx",
            },
            "auth": {"hf_token": ""},
            "chinese": {
                "engine": "funasr-paraformer",
                "translate_to_english": "true",
                "opencc_profile": "none",
                "translation_model": "facebook/nllb-200-distilled-600M",
            },
        }
    )
    return parser


def load_config(path: Path | str | None = None) -> configparser.ConfigParser:
    """Load config.ini, creating defaults when missing."""
    config_path = Path(path or DEFAULT_CONFIG_PATH)
    parser = _parser()
    if config_path.exists():
        parser.read(config_path, encoding="utf-8")
    return parser


def save_config(parser: configparser.ConfigParser, path: Path | str | None = None) -> None:
    """Persist config.ini to disk."""
    config_path = Path(path or DEFAULT_CONFIG_PATH)
    with config_path.open("w", encoding="utf-8") as handle:
        parser.write(handle)


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def get_whisper_settings(path: Path | str | None = None) -> dict[str, Any]:
    """Return normalized settings for the general WhisperX notebook."""
    parser = load_config(path)
    raw_language = parser.get("whisper", "language", fallback="en")
    if raw_language == "auto":
        language_label = "Auto-detect"
    else:
        language_label = next(
            (label for label, code in LANGUAGE_CHOICES.items() if code == raw_language),
            "English (en)",
        )

    return {
        "model": parser.get("whisper", "model", fallback="large-v3"),
        "language_label": language_label,
        "language": parser.get("whisper", "language", fallback="en"),
        "task": parser.get("whisper", "task", fallback="transcribe"),
        "batch_size": parser.getint("processing", "batch_size", fallback=8),
        "compute_type": parser.get("processing", "compute_type", fallback="auto"),
        "min_speakers": parser.get("processing", "min_speakers", fallback="").strip(),
        "max_speakers": parser.get("processing", "max_speakers", fallback="").strip(),
        "merge_speaker_turns": parser.getboolean("processing", "merge_speaker_turns", fallback=True),
        "overwrite_existing": parser.getboolean("processing", "overwrite_existing", fallback=False),
        "case_insensitive_pseudonyms": parser.getboolean(
            "processing", "case_insensitive_pseudonyms", fallback=True
        ),
        "input_folder": parser.get("files", "input_folder", fallback=""),
        "output_folder": parser.get("files", "output_folder", fallback=""),
        "pseudonyms_file": parser.get("files", "pseudonyms_file", fallback=""),
        "extensions": _split_csv(parser.get("files", "extensions", fallback=", ".join(DEFAULT_EXTENSIONS))),
        "output_formats": _split_csv(parser.get("files", "output_formats", fallback="csv, txt, json, vtt")),
    }


def get_chinese_settings(path: Path | str | None = None) -> dict[str, Any]:
    """Return normalized settings for the Chinese notebook."""
    base = get_whisper_settings(path)
    parser = load_config(path)
    base.update(
        {
            "engine": parser.get("chinese", "engine", fallback="funasr-paraformer"),
            "translate_to_english": parser.getboolean("chinese", "translate_to_english", fallback=True),
            "opencc_profile": parser.get("chinese", "opencc_profile", fallback="none"),
            "translation_model": parser.get(
                "chinese", "translation_model", fallback="facebook/nllb-200-distilled-600M"
            ),
            "language_label": "Chinese (zh)",
            "language": "zh",
        }
    )
    return base


def update_from_ui_values(
    parser: configparser.ConfigParser,
    values: dict[str, Any],
    notebook: str = "whisper",
) -> None:
    """Write widget values back into the config parser."""
    parser["whisper"]["model"] = values.get("model", parser["whisper"].get("model", "large-v3"))
    parser["whisper"]["language"] = values.get("language", parser["whisper"].get("language", "en"))
    parser["whisper"]["task"] = values.get("task", parser["whisper"].get("task", "transcribe"))
    parser["processing"]["batch_size"] = str(values.get("batch_size", 8))
    parser["processing"]["compute_type"] = values.get("compute_type", "auto")
    parser["processing"]["min_speakers"] = "" if values.get("min_speakers") in (None, "") else str(values["min_speakers"])
    parser["processing"]["max_speakers"] = "" if values.get("max_speakers") in (None, "") else str(values["max_speakers"])
    parser["processing"]["merge_speaker_turns"] = str(bool(values.get("merge_speaker_turns", True))).lower()
    parser["processing"]["overwrite_existing"] = str(bool(values.get("overwrite_existing", False))).lower()
    parser["processing"]["case_insensitive_pseudonyms"] = str(
        bool(values.get("case_insensitive_pseudonyms", True))
    ).lower()
    parser["files"]["input_folder"] = values.get("input_folder", "")
    parser["files"]["output_folder"] = values.get("output_folder", "")
    parser["files"]["pseudonyms_file"] = values.get("pseudonyms_file", "")
    parser["files"]["extensions"] = ", ".join(values.get("extensions", DEFAULT_EXTENSIONS))
    parser["files"]["output_formats"] = ", ".join(values.get("output_formats", OUTPUT_FORMATS))

    if notebook == "chinese":
        parser["chinese"]["engine"] = values.get("engine", "funasr-paraformer")
        parser["chinese"]["translate_to_english"] = str(bool(values.get("translate_to_english", True))).lower()
        parser["chinese"]["opencc_profile"] = values.get("opencc_profile", "none")
        parser["chinese"]["translation_model"] = values.get(
            "translation_model", "facebook/nllb-200-distilled-600M"
        )
