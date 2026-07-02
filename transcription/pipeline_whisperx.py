"""WhisperX transcription pipeline with model reuse and batch processing."""

from __future__ import annotations

import gc
import logging
import os
import time
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import whisperx

from transcription.device import detect_device
from transcription.exports import find_audio_files, output_exists, save_transcripts
from transcription.manifest import append_error, append_result, create_manifest, finalize_manifest, save_manifest
from transcription.pseudonyms import anonymize_segments, load_pseudonym_dict

warnings.filterwarnings("ignore", message=".*set_audio_backend has been deprecated.*")
warnings.filterwarnings("ignore", message=".*get_audio_backend has been deprecated.*")
warnings.filterwarnings("ignore", message=".*Module 'speechbrain.pretrained' was deprecated.*")
warnings.filterwarnings("ignore", message=".*AudioMetaData.*moved to.*")
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("speechbrain.utils.quirks").setLevel(logging.WARNING)


@dataclass
class WhisperXModels:
    whisper_model: Any
    align_model: Any
    align_metadata: Any
    diarize_model: Any
    device: str
    compute_type: str
    language: str | None


@dataclass
class BatchRunResult:
    processed: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    manifest_path: str = ""


ProgressCallback = Callable[[str, int, int, str], None]


def _optional_int(value: Any) -> int | None:
    if value in (None, "", "None"):
        return None
    return int(value)


def load_models(
    whisper_model_name: str,
    language: str | None,
    hf_token: str,
    compute_type: str | None = None,
) -> WhisperXModels:
    """Load WhisperX models once for batch processing."""
    device_info = detect_device(None if compute_type in (None, "auto") else compute_type)
    device = device_info.device
    resolved_compute = device_info.compute_type if compute_type in (None, "auto") else compute_type
    align_language = language or "en"

    whisper_model = whisperx.load_model(whisper_model_name, device, compute_type=resolved_compute)
    align_model, align_metadata = whisperx.load_align_model(language_code=align_language, device=device)
    diarize_model = whisperx.diarize.DiarizationPipeline(token=hf_token, device=device)

    return WhisperXModels(
        whisper_model=whisper_model,
        align_model=align_model,
        align_metadata=align_metadata,
        diarize_model=diarize_model,
        device=device,
        compute_type=resolved_compute,
        language=language,
    )


def unload_models(models: WhisperXModels | None) -> None:
    """Free GPU/CPU memory."""
    if models is None:
        return
    del models.whisper_model
    del models.align_model
    del models.diarize_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def process_single_file(
    audio_file: str,
    models: WhisperXModels,
    settings: dict[str, Any],
    pseudonym_dict: dict[str, str] | None = None,
) -> list[dict]:
    """Transcribe, align, and diarize one audio file."""
    audio = whisperx.load_audio(audio_file)
    transcribe_kwargs: dict[str, Any] = {"batch_size": settings["batch_size"]}
    if models.language:
        transcribe_kwargs["language"] = models.language
    transcribe_kwargs["task"] = settings.get("task", "transcribe")

    result = models.whisper_model.transcribe(audio, **transcribe_kwargs)
    detected_language = result.get("language", models.language or "en")

    if models.language is None:
        align_model, align_metadata = whisperx.load_align_model(
            language_code=detected_language,
            device=models.device,
        )
        models.align_model = align_model
        models.align_metadata = align_metadata

    result = whisperx.align(
        result["segments"],
        models.align_model,
        models.align_metadata,
        audio,
        models.device,
        return_char_alignments=False,
    )

    diarize_kwargs: dict[str, Any] = {}
    min_speakers = _optional_int(settings.get("min_speakers"))
    max_speakers = _optional_int(settings.get("max_speakers"))
    if min_speakers is not None:
        diarize_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diarize_kwargs["max_speakers"] = max_speakers

    diarize_segments = models.diarize_model(audio, **diarize_kwargs)
    result = whisperx.assign_word_speakers(diarize_segments, result)
    segments = result.get("segments", [])

    if pseudonym_dict:
        segments = anonymize_segments(
            segments,
            pseudonym_dict,
            case_insensitive=settings.get("case_insensitive_pseudonyms", True),
        )
    return segments


def run_batch(
    settings: dict[str, Any],
    progress_callback: ProgressCallback | None = None,
) -> BatchRunResult:
    """Run transcription over all files in the configured input folder."""
    input_folder = settings["input_folder"]
    output_folder = settings["output_folder"]
    extensions = settings.get("extensions", [])
    output_formats = settings.get("output_formats", ["csv", "txt", "json", "vtt"])
    overwrite = settings.get("overwrite_existing", False)
    merge_turns = settings.get("merge_speaker_turns", False)

    audio_files = find_audio_files(input_folder, extensions)
    pseudonym_dict = load_pseudonym_dict(settings.get("pseudonyms_file") or None)
    hf_token = os.getenv("HF_TOKEN", "").strip().strip('"').strip("'")

    language = settings.get("language")
    if language in ("auto", "Auto-detect", None, ""):
        language = None

    manifest = create_manifest(settings, audio_files, output_folder)
    result = BatchRunResult()
    models = load_models(
        whisper_model_name=settings["model"],
        language=language,
        hf_token=hf_token,
        compute_type=settings.get("compute_type", "auto"),
    )

    total = len(audio_files)
    try:
        for index, audio_file in enumerate(audio_files, start=1):
            relative_path = os.path.relpath(audio_file, input_folder)
            target_dir = os.path.join(output_folder, os.path.dirname(relative_path))

            if not overwrite and output_exists(target_dir, relative_path, output_formats):
                result.skipped.append(audio_file)
                if progress_callback:
                    progress_callback("skipped", index, total, f"Skipped existing output for {relative_path}")
                continue

            started = time.time()
            stage = "transcribing"
            if progress_callback:
                progress_callback(stage, index, total, f"Processing {relative_path}")

            try:
                segments = process_single_file(audio_file, models, settings, pseudonym_dict)
                stage = "saving"
                if progress_callback:
                    progress_callback(stage, index, total, f"Saving outputs for {relative_path}")

                saved = save_transcripts(
                    segments,
                    target_dir,
                    relative_path,
                    output_formats=output_formats,
                    merge_speaker_turns_flag=merge_turns,
                    bilingual=False,
                )
                elapsed = round(time.time() - started, 2)
                file_result = {
                    "file": audio_file,
                    "relative_path": relative_path,
                    "elapsed_seconds": elapsed,
                    "outputs": saved,
                }
                result.processed.append(file_result)
                append_result(manifest, file_result)
            except Exception as exc:
                error_text = traceback.format_exc()
                result.errors.append({"file": audio_file, "error": str(exc)})
                append_error(manifest, audio_file, error_text)
                if progress_callback:
                    progress_callback("error", index, total, f"Failed on {relative_path}: {exc}")
    finally:
        unload_models(models)
        finalize_manifest(manifest)
        result.manifest_path = save_manifest(manifest, output_folder)

    return result
