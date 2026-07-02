"""Environment validation helpers for notebook users."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from transcription.config import DEFAULT_CONFIG_PATH
from transcription.device import detect_device, describe_runtime
from transcription.pseudonyms import load_pseudonym_dict


@dataclass
class CheckResult:
    name: str
    ok: bool
    message: str
    fix: str = ""


@dataclass
class SetupReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def to_markdown(self) -> str:
        lines = ["### Setup check results", ""]
        for check in self.checks:
            icon = "✅" if check.ok else "❌"
            lines.append(f"{icon} **{check.name}**: {check.message}")
            if not check.ok and check.fix:
                lines.append(f"   - Fix: {check.fix}")
        lines.append("")
        lines.append("✅ All checks passed." if self.ok else "❌ Fix the failed checks above before running.")
        return "\n".join(lines)


def _check_ffmpeg() -> CheckResult:
    if shutil.which("ffmpeg"):
        return CheckResult("ffmpeg", True, "ffmpeg is available on PATH.")
    return CheckResult(
        "ffmpeg",
        False,
        "ffmpeg was not found.",
        "Install ffmpeg and add it to your PATH. On macOS: `brew install ffmpeg`. On Windows: download from ffmpeg.org.",
    )


def _check_hf_token() -> CheckResult:
    load_dotenv()
    token = os.getenv("HF_TOKEN", "").strip().strip('"').strip("'")
    if not token or token.upper().startswith("REPLACE"):
        return CheckResult(
            "Hugging Face token",
            False,
            "HF_TOKEN is missing or still set to the placeholder value.",
            "Create a free token at huggingface.co/settings/tokens, accept the pyannote model terms, and put it in `.env` as HF_TOKEN=\"your-token\".",
        )
    return CheckResult("Hugging Face token", True, "HF_TOKEN is present in the environment.")


def _check_pseudonyms(path: str | None) -> CheckResult:
    if not path:
        return CheckResult("Pseudonyms CSV", True, "No pseudonyms file selected.")
    try:
        mapping = load_pseudonym_dict(path)
        return CheckResult("Pseudonyms CSV", True, f"Loaded {len(mapping)} pseudonym mappings.")
    except Exception as exc:
        return CheckResult("Pseudonyms CSV", False, str(exc), "Use a CSV with columns: name, pseudonym.")


def _check_folders(input_folder: str | None, output_folder: str | None) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not input_folder:
        results.append(
            CheckResult("Input folder", False, "No input folder selected.", "Choose the folder containing your audio/video files.")
        )
    elif not Path(input_folder).exists():
        results.append(CheckResult("Input folder", False, f"Folder does not exist: {input_folder}"))
    else:
        results.append(CheckResult("Input folder", True, f"Using input folder: {input_folder}"))

    if not output_folder:
        results.append(
            CheckResult(
                "Output folder",
                False,
                "No output folder selected.",
                "Choose where transcript files should be saved.",
            )
        )
    elif not Path(output_folder).exists():
        results.append(
            CheckResult(
                "Output folder",
                False,
                f"Output folder does not exist yet: {output_folder}",
                "The folder will be created automatically when you run, or create it now.",
            )
        )
    else:
        results.append(CheckResult("Output folder", True, f"Using output folder: {output_folder}"))
    return results


def _check_whisperx() -> CheckResult:
    try:
        import whisperx  # noqa: F401

        return CheckResult("WhisperX", True, "WhisperX is installed.")
    except ImportError:
        return CheckResult(
            "WhisperX",
            False,
            "WhisperX is not installed.",
            "Run `pip install whisperx` in your conda environment.",
        )


def _check_chinese_dependencies(engine: str, translate: bool) -> list[CheckResult]:
    results: list[CheckResult] = []
    if engine.startswith("funasr"):
        try:
            import funasr  # noqa: F401

            results.append(CheckResult("FunASR", True, "FunASR is installed."))
        except ImportError:
            results.append(
                CheckResult(
                    "FunASR",
                    False,
                    "FunASR is not installed.",
                    "Run `pip install funasr modelscope`.",
                )
            )
    if translate:
        try:
            import transformers  # noqa: F401

            results.append(CheckResult("Translation model", True, "transformers is installed for English translation."))
        except ImportError:
            results.append(
                CheckResult(
                    "Translation model",
                    False,
                    "transformers is not installed.",
                    "Run `pip install transformers sentencepiece`.",
                )
            )
    return results


def run_setup_check(
    input_folder: str | None = None,
    output_folder: str | None = None,
    pseudonyms_file: str | None = None,
    notebook: str = "whisper",
    engine: str = "funasr-paraformer",
    translate_to_english: bool = True,
) -> SetupReport:
    """Run all setup checks and return a structured report."""
    report = SetupReport()
    report.checks.append(CheckResult("Runtime", True, describe_runtime()))
    report.checks.append(_check_ffmpeg())
    report.checks.append(_check_hf_token())
    report.checks.append(_check_whisperx())
    report.checks.extend(_check_folders(input_folder, output_folder))
    report.checks.append(_check_pseudonyms(pseudonyms_file))

    if notebook == "chinese":
        report.checks.extend(_check_chinese_dependencies(engine, translate_to_english))

    device_info = detect_device()
    if device_info.note:
        report.checks.append(CheckResult("Performance note", True, device_info.note))

    if DEFAULT_CONFIG_PATH.exists():
        report.checks.append(CheckResult("Config file", True, f"Found config at {DEFAULT_CONFIG_PATH}"))
    else:
        report.checks.append(
            CheckResult(
                "Config file",
                True,
                "No saved config yet; defaults will be used and saved after your first run.",
            )
        )

    return report
