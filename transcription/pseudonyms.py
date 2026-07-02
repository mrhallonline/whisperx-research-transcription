"""Whole-word pseudonym replacement for research transcripts."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def load_pseudonym_dict(path: str | Path | None) -> dict[str, str]:
    """Load a name -> pseudonym mapping from CSV."""
    if not path:
        return {}
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Pseudonyms file not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    columns = {col.strip().lower(): col for col in frame.columns}
    if "name" not in columns or "pseudonym" not in columns:
        raise ValueError("Pseudonyms CSV must contain 'name' and 'pseudonym' columns.")

    mapping: dict[str, str] = {}
    for _, row in frame.iterrows():
        name = str(row[columns["name"]]).strip()
        pseudonym = str(row[columns["pseudonym"]]).strip()
        if name:
            mapping[name] = pseudonym
    return mapping


def anonymize_text(text: str, pseudonym_dict: dict[str, str], case_insensitive: bool = True) -> str:
    """Replace names using whole-word matching to avoid partial replacements."""
    if not pseudonym_dict or not text:
        return text

    updated = text
    for real_name, pseudonym in sorted(pseudonym_dict.items(), key=lambda item: len(item[0]), reverse=True):
        escaped = re.escape(real_name)
        flags = re.IGNORECASE if case_insensitive else 0
        if re.search(r"[A-Za-z]", real_name):
            pattern = rf"\b{escaped}\b"
        else:
            pattern = rf"(?<!\w){escaped}(?!\w)"
        updated = re.sub(pattern, pseudonym, updated, flags=flags)
    return updated


def anonymize_segments(
    segments: list[dict],
    pseudonym_dict: dict[str, str],
    case_insensitive: bool = True,
    text_keys: tuple[str, ...] = ("text", "text_zh", "text_en"),
) -> list[dict]:
    """Apply pseudonym replacement to one or more text fields on each segment."""
    if not pseudonym_dict:
        return segments

    updated_segments: list[dict] = []
    for segment in segments:
        new_segment = dict(segment)
        for key in text_keys:
            if key in new_segment and new_segment[key]:
                new_segment[key] = anonymize_text(str(new_segment[key]), pseudonym_dict, case_insensitive)
        updated_segments.append(new_segment)
    return updated_segments
