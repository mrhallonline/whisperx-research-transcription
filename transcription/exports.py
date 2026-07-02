"""Export transcripts to research-friendly file formats."""

from __future__ import annotations

import json
import os
from typing import Iterable

import pandas as pd
import webvtt

from transcription.merge import (
    format_vtt_timestamp,
    merge_bilingual_turns,
    merge_speaker_turns,
    save_docx,
    save_srt,
    save_timestamped_txt,
    segments_to_dataframe,
)


def _base_paths(output_dir: str, relative_path: str, suffix: str = "") -> tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    base_filename = os.path.splitext(os.path.basename(relative_path))[0]
    stem = f"{base_filename}_transcription{suffix}"
    return output_dir, stem


def save_transcripts(
    segments: list[dict],
    output_dir: str,
    relative_path: str,
    output_formats: list[str] | None = None,
    merge_speaker_turns_flag: bool = False,
    bilingual: bool = False,
) -> dict[str, str]:
    """Save transcript segments to selected formats."""
    output_formats = output_formats or ["csv", "txt", "json", "vtt"]
    working_segments = list(segments)
    if merge_speaker_turns_flag:
        working_segments = merge_bilingual_turns(working_segments) if bilingual else merge_speaker_turns(working_segments)

    suffix = "-merged" if merge_speaker_turns_flag else ""
    output_dir, stem = _base_paths(output_dir, relative_path, suffix=suffix)
    saved: dict[str, str] = {}

    frame = segments_to_dataframe(working_segments)
    if "csv" in output_formats:
        csv_path = os.path.join(output_dir, f"{stem}.csv")
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
        saved["csv"] = csv_path

    if "txt" in output_formats:
        txt_path = os.path.join(output_dir, f"{stem}.txt")
        with open(txt_path, "w", encoding="utf-8") as handle:
            for segment in working_segments:
                if bilingual and "text_zh" in segment:
                    handle.write(f"{segment.get('text_zh', '').strip()}\n")
                    if segment.get("text_en"):
                        handle.write(f"{segment.get('text_en', '').strip()}\n")
                    handle.write("\n")
                else:
                    handle.write(f"{segment.get('text', '').strip()}\n")
        saved["txt"] = txt_path

    if "json" in output_formats:
        json_path = os.path.join(output_dir, f"{stem}.json")
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(working_segments, handle, ensure_ascii=False, indent=2)
        saved["json"] = json_path

    if "vtt" in output_formats:
        vtt_path = os.path.join(output_dir, f"{stem}.vtt")
        vtt = webvtt.WebVTT()
        for segment in working_segments:
            caption = webvtt.Caption()
            caption.start = format_vtt_timestamp(segment["start"])
            caption.end = format_vtt_timestamp(segment["end"])
            if bilingual and "text_zh" in segment:
                lines = [segment.get("text_zh", "").strip()]
                if segment.get("text_en"):
                    lines.append(segment.get("text_en", "").strip())
                caption.lines = lines
            else:
                caption.lines = [f"{segment.get('sentence_number', '')}: {segment.get('text', '').strip()}"]
            vtt.captions.append(caption)
        vtt.save(vtt_path)
        saved["vtt"] = vtt_path

    if "srt" in output_formats:
        srt_path = os.path.join(output_dir, f"{stem}.srt")
        save_srt(working_segments, srt_path)
        saved["srt"] = srt_path

    if "docx" in output_formats:
        docx_path = os.path.join(output_dir, f"{stem}.docx")
        save_docx(working_segments, docx_path, title=f"Transcript: {stem}")
        saved["docx"] = docx_path

    if bilingual:
        zh_segments = [
            {**segment, "text": segment.get("text_zh", segment.get("text", ""))} for segment in working_segments
        ]
        en_segments = [
            {**segment, "text": segment.get("text_en", "")} for segment in working_segments if segment.get("text_en")
        ]
        if "txt" in output_formats:
            zh_txt = os.path.join(output_dir, f"{stem}_zh.txt")
            save_timestamped_txt(zh_segments, zh_txt)
            saved["txt_zh"] = zh_txt
            if en_segments:
                en_txt = os.path.join(output_dir, f"{stem}_en.txt")
                save_timestamped_txt(en_segments, en_txt)
                saved["txt_en"] = en_txt
        if "vtt" in output_formats:
            zh_vtt = os.path.join(output_dir, f"{stem}_zh.vtt")
            vtt = webvtt.WebVTT()
            for segment in zh_segments:
                caption = webvtt.Caption()
                caption.start = format_vtt_timestamp(segment["start"])
                caption.end = format_vtt_timestamp(segment["end"])
                caption.lines = [segment.get("text", "").strip()]
                vtt.captions.append(caption)
            vtt.save(zh_vtt)
            saved["vtt_zh"] = zh_vtt
            if en_segments:
                en_vtt = os.path.join(output_dir, f"{stem}_en.vtt")
                vtt_en = webvtt.WebVTT()
                for segment in en_segments:
                    caption = webvtt.Caption()
                    caption.start = format_vtt_timestamp(segment["start"])
                    caption.end = format_vtt_timestamp(segment["end"])
                    caption.lines = [segment.get("text", "").strip()]
                    vtt_en.captions.append(caption)
                vtt_en.save(en_vtt)
                saved["vtt_en"] = en_vtt
        if "srt" in output_formats:
            zh_srt = os.path.join(output_dir, f"{stem}_zh.srt")
            save_srt(zh_segments, zh_srt, speaker_prefix=True)
            saved["srt_zh"] = zh_srt
            if en_segments:
                en_srt = os.path.join(output_dir, f"{stem}_en.srt")
                save_srt(en_segments, en_srt, speaker_prefix=True)
                saved["srt_en"] = en_srt

    return saved


def output_exists(output_dir: str, relative_path: str, output_formats: list[str] | None = None) -> bool:
    """Return True when the primary CSV output already exists."""
    output_formats = output_formats or ["csv"]
    if "csv" not in output_formats:
        return False
    _, stem = _base_paths(output_dir, relative_path)
    csv_path = os.path.join(output_dir, f"{stem}.csv")
    return os.path.exists(csv_path)


def find_audio_files(base_dir: str, extensions: Iterable[str]) -> list[str]:
    """Recursively collect audio/video files."""
    normalized = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    matches: list[str] = []
    for root, _, files in os.walk(base_dir):
        for filename in files:
            if any(filename.lower().endswith(ext) for ext in normalized):
                matches.append(os.path.join(root, filename))
    return sorted(matches)
