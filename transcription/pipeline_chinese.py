"""Chinese-focused transcription pipeline with bilingual export."""

from __future__ import annotations

import gc
import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import whisperx

from transcription.device import detect_device
from transcription.exports import find_audio_files, output_exists, save_transcripts
from transcription.manifest import append_error, append_result, create_manifest, finalize_manifest, save_manifest
from transcription.pipeline_whisperx import WhisperXModels, load_models, process_single_file, unload_models
from transcription.pseudonyms import anonymize_segments, load_pseudonym_dict
from transcription.translation import ChineseTranslator, apply_opencc

ProgressCallback = Callable[[str, int, int, str], None]

FUNASR_MODELS = {
    "funasr-paraformer": "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "funasr-sensevoice": "iic/SenseVoiceSmall",
}

BELLE_WHISPER_MODEL = "Belle-whisper-large-v3-zh"


@dataclass
class ChineseModels:
    engine: str
    funasr_model: Any | None = None
    whisper_models: WhisperXModels | None = None
    diarize_model: Any | None = None
    device: str = "cpu"


@dataclass
class BatchRunResult:
    processed: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    manifest_path: str = ""


def _optional_int(value: Any) -> int | None:
    if value in (None, "", "None"):
        return None
    return int(value)


def _funasr_segments(result: list[dict] | dict, fallback_text: str = "") -> list[dict]:
    """Normalize FunASR output into WhisperX-like segments."""
    if isinstance(result, dict):
        payload = result
        if "sentence_info" in payload:
            segments = []
            for index, item in enumerate(payload["sentence_info"], start=1):
                segments.append(
                    {
                        "start": float(item.get("start", 0)) / 1000.0 if item.get("start", 0) > 1000 else float(item.get("start", 0)),
                        "end": float(item.get("end", 0)) / 1000.0 if item.get("end", 0) > 1000 else float(item.get("end", 0)),
                        "text": str(item.get("text", "")).strip(),
                        "speaker": "SPEAKER_00",
                        "sentence_number": index,
                    }
                )
            if segments:
                return segments
        text = str(payload.get("text", fallback_text)).strip()
        if text:
            return [{"start": 0.0, "end": 0.0, "text": text, "speaker": "SPEAKER_00", "sentence_number": 1}]
        return []

    if isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, dict):
            return _funasr_segments(first, fallback_text=fallback_text)
        if isinstance(first, str):
            return [{"start": 0.0, "end": 0.0, "text": first.strip(), "speaker": "SPEAKER_00", "sentence_number": 1}]
    return []


def load_chinese_models(engine: str, hf_token: str, compute_type: str | None = None) -> ChineseModels:
    """Load the selected Chinese ASR engine and diarization model."""
    device_info = detect_device(None if compute_type in (None, "auto") else compute_type)
    device = device_info.device

    if engine.startswith("funasr"):
        from funasr import AutoModel

        model_id = FUNASR_MODELS[engine]
        funasr_model = AutoModel(
            model=model_id,
            vad_model="fsmn-vad",
            punc_model="ct-punc",
            disable_update=True,
        )
        diarize_model = whisperx.diarize.DiarizationPipeline(token=hf_token, device=device)
        return ChineseModels(engine=engine, funasr_model=funasr_model, diarize_model=diarize_model, device=device)

    if engine == "belle-whisper":
        try:
            whisper_models = load_models(
                whisper_model_name=BELLE_WHISPER_MODEL,
                language="zh",
                hf_token=hf_token,
                compute_type=compute_type,
            )
        except Exception:
            whisper_models = load_models(
                whisper_model_name="large-v3",
                language="zh",
                hf_token=hf_token,
                compute_type=compute_type,
            )
    else:
        whisper_models = load_models(
            whisper_model_name="large-v3",
            language="zh",
            hf_token=hf_token,
            compute_type=compute_type,
        )
    return ChineseModels(engine=engine, whisper_models=whisper_models, device=whisper_models.device)


def unload_chinese_models(models: ChineseModels | None) -> None:
    if models is None:
        return
    if models.whisper_models is not None:
        unload_models(models.whisper_models)
    models.funasr_model = None
    models.diarize_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _assign_speakers(segments: list[dict], audio, diarize_model, settings: dict[str, Any]) -> list[dict]:
    if not segments or diarize_model is None:
        return segments

    diarize_kwargs: dict[str, Any] = {}
    min_speakers = _optional_int(settings.get("min_speakers"))
    max_speakers = _optional_int(settings.get("max_speakers"))
    if min_speakers is not None:
        diarize_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diarize_kwargs["max_speakers"] = max_speakers

    diarize_segments = diarize_model(audio, **diarize_kwargs)
    wrapped = {"segments": segments}
    assigned = whisperx.assign_word_speakers(diarize_segments, wrapped)
    return assigned.get("segments", segments)


def transcribe_with_funasr(audio_file: str, models: ChineseModels, settings: dict[str, Any]) -> list[dict]:
    audio = whisperx.load_audio(audio_file)
    assert models.funasr_model is not None

    if models.engine == "funasr-sensevoice":
        raw = models.funasr_model.generate(input=audio_file, cache={}, language="zh", use_itn=True)
    else:
        raw = models.funasr_model.generate(input=audio_file, sentence_timestamp=True, cache={})

    segments = _funasr_segments(raw if isinstance(raw, list) else raw)
    for index, segment in enumerate(segments, start=1):
        segment["text_zh"] = segment.get("text", "")
        segment["sentence_number"] = index

    segments = _assign_speakers(segments, audio, models.diarize_model, settings)
    return segments


def transcribe_with_belle(audio_file: str, models: ChineseModels, settings: dict[str, Any]) -> list[dict]:
    assert models.whisper_models is not None
    segments = process_single_file(audio_file, models.whisper_models, settings, pseudonym_dict=None)
    for segment in segments:
        segment["text_zh"] = segment.get("text", "")
    return segments


def process_chinese_file(
    audio_file: str,
    models: ChineseModels,
    settings: dict[str, Any],
    translator: ChineseTranslator | None = None,
    pseudonym_dict: dict[str, str] | None = None,
) -> list[dict]:
    if models.engine.startswith("funasr"):
        segments = transcribe_with_funasr(audio_file, models, settings)
    else:
        segments = transcribe_with_belle(audio_file, models, settings)

    segments = apply_opencc(segments, settings.get("opencc_profile", "none"))

    if settings.get("translate_to_english", True) and translator is not None:
        segments = translator.translate_segments(segments)

    if pseudonym_dict:
        segments = anonymize_segments(
            segments,
            pseudonym_dict,
            case_insensitive=settings.get("case_insensitive_pseudonyms", True),
            text_keys=("text", "text_zh", "text_en"),
        )
    return segments


def run_chinese_batch(
    settings: dict[str, Any],
    progress_callback: ProgressCallback | None = None,
) -> BatchRunResult:
    input_folder = settings["input_folder"]
    output_folder = settings["output_folder"]
    extensions = settings.get("extensions", [])
    output_formats = settings.get("output_formats", ["csv", "txt", "json", "vtt", "docx"])
    overwrite = settings.get("overwrite_existing", False)
    merge_turns = settings.get("merge_speaker_turns", True)

    audio_files = find_audio_files(input_folder, extensions)
    pseudonym_dict = load_pseudonym_dict(settings.get("pseudonyms_file") or None)
    hf_token = os.getenv("HF_TOKEN", "").strip().strip('"').strip("'")

    manifest = create_manifest(settings, audio_files, output_folder)
    result = BatchRunResult()
    models = load_chinese_models(
        engine=settings.get("engine", "funasr-paraformer"),
        hf_token=hf_token,
        compute_type=settings.get("compute_type", "auto"),
    )
    translator = ChineseTranslator(settings.get("translation_model", "facebook/nllb-200-distilled-600M")) if settings.get(
        "translate_to_english", True
    ) else None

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
            if progress_callback:
                progress_callback("transcribing", index, total, f"Processing {relative_path}")

            try:
                segments = process_chinese_file(
                    audio_file,
                    models,
                    settings,
                    translator=translator,
                    pseudonym_dict=pseudonym_dict,
                )
                if progress_callback:
                    progress_callback("saving", index, total, f"Saving outputs for {relative_path}")

                saved = save_transcripts(
                    segments,
                    target_dir,
                    relative_path,
                    output_formats=output_formats,
                    merge_speaker_turns_flag=merge_turns,
                    bilingual=True,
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
        unload_chinese_models(models)
        finalize_manifest(manifest)
        result.manifest_path = save_manifest(manifest, output_folder, name="run_manifest_chinese.json")

    return result
