"""Merge consecutive speaker turns and export research-friendly formats."""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Iterable

import pandas as pd

try:
    from docx import Document
    from docx.shared import Pt
except ImportError:  # pragma: no cover - optional dependency
    Document = None
    Pt = None


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp."""
    total = timedelta(seconds=float(seconds))
    hours, remainder = divmod(total.total_seconds(), 3600)
    minutes, seconds = divmod(remainder, 60)
    millis = int((total.total_seconds() % 1) * 1000)
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02},{millis:03}"


def format_vtt_timestamp(seconds: float) -> str:
    """Format seconds as a WebVTT timestamp."""
    hours, remainder = divmod(float(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = int((seconds % 1) * 1000)
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}.{milliseconds:03}"


def segments_to_dataframe(segments: Iterable[dict]) -> pd.DataFrame:
    """Normalize WhisperX segments into a dataframe."""
    rows = []
    for index, segment in enumerate(segments, start=1):
        row = dict(segment)
        row["sentence_number"] = index
        rows.append(row)
    frame = pd.DataFrame(rows)
    if "text" in frame.columns:
        frame["text"] = frame["text"].astype(str).str.lstrip()
    return frame


def merge_speaker_turns(segments: list[dict]) -> list[dict]:
    """Merge consecutive rows from the same speaker."""
    if not segments:
        return []

    sorted_segments = sorted(segments, key=lambda item: float(item.get("start", 0)))
    merged: list[dict] = []
    current_speaker = None
    current_text: list[str] = []
    current_start = None
    current_end = None

    for segment in sorted_segments:
        speaker = str(segment.get("speaker", "UNKNOWN"))
        text = str(segment.get("text", "")).strip()
        start = float(segment.get("start", 0))
        end = float(segment.get("end", start))

        if speaker != current_speaker:
            if current_speaker is not None:
                merged.append(
                    {
                        "speaker": current_speaker,
                        "text": " ".join(part for part in current_text if part),
                        "start": current_start,
                        "end": current_end,
                    }
                )
            current_speaker = speaker
            current_text = [text] if text else []
            current_start = start
            current_end = end
        else:
            if text:
                current_text.append(text)
            current_end = end

    if current_speaker is not None:
        merged.append(
            {
                "speaker": current_speaker,
                "text": " ".join(part for part in current_text if part),
                "start": current_start,
                "end": current_end,
            }
        )

    for index, segment in enumerate(merged, start=1):
        segment["sentence_number"] = index
    return merged


def merge_bilingual_turns(segments: list[dict]) -> list[dict]:
    """Merge consecutive bilingual speaker turns while preserving zh/en columns."""
    if not segments:
        return []

    sorted_segments = sorted(segments, key=lambda item: float(item.get("start", 0)))
    merged: list[dict] = []
    current_speaker = None
    current_text: list[str] = []
    current_text_zh: list[str] = []
    current_text_en: list[str] = []
    current_start = None
    current_end = None

    for segment in sorted_segments:
        speaker = str(segment.get("speaker", "UNKNOWN"))
        text = str(segment.get("text", segment.get("text_zh", ""))).strip()
        text_zh = str(segment.get("text_zh", text)).strip()
        text_en = str(segment.get("text_en", "")).strip()
        start = float(segment.get("start", 0))
        end = float(segment.get("end", start))

        if speaker != current_speaker:
            if current_speaker is not None:
                merged.append(
                    {
                        "speaker": current_speaker,
                        "text": " ".join(current_text),
                        "text_zh": " ".join(current_text_zh),
                        "text_en": " ".join(current_text_en),
                        "start": current_start,
                        "end": current_end,
                    }
                )
            current_speaker = speaker
            current_text = [text] if text else []
            current_text_zh = [text_zh] if text_zh else []
            current_text_en = [text_en] if text_en else []
            current_start = start
            current_end = end
        else:
            if text:
                current_text.append(text)
            if text_zh:
                current_text_zh.append(text_zh)
            if text_en:
                current_text_en.append(text_en)
            current_end = end

    if current_speaker is not None:
        merged.append(
            {
                "speaker": current_speaker,
                "text": " ".join(current_text),
                "text_zh": " ".join(current_text_zh),
                "text_en": " ".join(current_text_en),
                "start": current_start,
                "end": current_end,
            }
        )

    for index, segment in enumerate(merged, start=1):
        segment["sentence_number"] = index
    return merged


def save_srt(segments: list[dict], output_path: str, speaker_prefix: bool = True) -> None:
    """Write subtitle file from segments."""
    with open(output_path, "w", encoding="utf-8") as handle:
        for index, segment in enumerate(segments, start=1):
            speaker = str(segment.get("speaker", "UNKNOWN")).upper()
            text = str(segment.get("text", "")).strip()
            if speaker_prefix:
                line = f"[{speaker}]: {text}"
            else:
                line = text
            handle.write(f"{index}\n")
            handle.write(
                f"{format_srt_timestamp(segment['start'])} --> {format_srt_timestamp(segment['end'])}\n"
            )
            handle.write(f"{line}\n\n")


def save_timestamped_txt(segments: list[dict], output_path: str) -> None:
    """Write a readable transcript with timestamps and speakers."""
    with open(output_path, "w", encoding="utf-8") as handle:
        for segment in segments:
            start = format_srt_timestamp(segment["start"]).replace(",", ".")
            speaker = str(segment.get("speaker", "UNKNOWN")).upper()
            text = str(segment.get("text", "")).strip()
            handle.write(f"[{start}] {speaker}: {text}\n\n")


def save_docx(segments: list[dict], output_path: str, title: str) -> None:
    """Export merged transcript to Word."""
    if Document is None:
        raise ImportError("python-docx is required for DOCX export. Install with: pip install python-docx")

    document = Document()
    document.add_heading(title, level=1)
    for segment in segments:
        start = format_srt_timestamp(segment["start"]).replace(",", ".")
        speaker = str(segment.get("speaker", "UNKNOWN")).upper()
        paragraph = document.add_paragraph()
        paragraph.add_run(f"[{start}] {speaker}").bold = True

        text = str(segment.get("text", "")).strip()
        if "text_zh" in segment and "text_en" in segment:
            text_block = document.add_paragraph()
            text_block.add_run(str(segment.get("text_zh", "")).strip())
            translation = document.add_paragraph()
            run = translation.add_run(str(segment.get("text_en", "")).strip())
            run.italic = True
            if Pt is not None:
                run.font.size = Pt(11)
        else:
            body = document.add_paragraph()
            run = body.add_run(text)
            if Pt is not None:
                run.font.size = Pt(11)

    document.save(output_path)


def process_existing_csv(
    csv_path: str,
    output_suffix: str = "-merged",
    output_formats: list[str] | None = None,
) -> dict[str, str]:
    """Re-process an existing WhisperX CSV into merged outputs."""
    output_formats = output_formats or ["csv", "txt", "srt", "docx"]
    frame = pd.read_csv(csv_path)
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    required = {"speaker", "text", "start", "end"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {', '.join(sorted(missing))}")

    segments = frame.to_dict(orient="records")
    merged = merge_speaker_turns(segments)
    base, _ = os.path.splitext(csv_path)
    outputs: dict[str, str] = {}

    if "csv" in output_formats:
        csv_out = f"{base}{output_suffix}.csv"
        pd.DataFrame(merged).to_csv(csv_out, index=False, encoding="utf-8-sig")
        outputs["csv"] = csv_out
    if "txt" in output_formats:
        txt_out = f"{base}{output_suffix}.txt"
        save_timestamped_txt(merged, txt_out)
        outputs["txt"] = txt_out
    if "srt" in output_formats:
        srt_out = f"{base}{output_suffix}.srt"
        save_srt(merged, srt_out)
        outputs["srt"] = srt_out
    if "docx" in output_formats:
        docx_out = f"{base}{output_suffix}.docx"
        save_docx(merged, docx_out, title=os.path.basename(csv_path))
        outputs["docx"] = docx_out
    return outputs
