"""Segment-level Chinese to English translation for bilingual transcripts."""

from __future__ import annotations

from typing import Any

try:
    from opencc import OpenCC
except ImportError:  # pragma: no cover
    OpenCC = None

try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None


class ChineseTranslator:
    """Lazy-loaded local translation model."""

    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        if AutoTokenizer is None or AutoModelForSeq2SeqLM is None:
            raise ImportError("transformers is required for translation. Install with: pip install transformers sentencepiece")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def translate_text(self, text: str) -> str:
        if not text.strip():
            return ""
        self.load()
        assert self.tokenizer is not None and self.model is not None
        self.tokenizer.src_lang = "zho_Hans"
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        generated = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids("eng_Latn"),
            max_new_tokens=512,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def translate_segments(self, segments: list[dict]) -> list[dict]:
        translated_segments: list[dict] = []
        for segment in segments:
            updated = dict(segment)
            source = str(segment.get("text_zh", segment.get("text", ""))).strip()
            updated["text_zh"] = source
            updated["text_en"] = self.translate_text(source)
            updated["text"] = source
            translated_segments.append(updated)
        return translated_segments


def apply_opencc(segments: list[dict], profile: str) -> list[dict]:
    """Convert Chinese text between simplified and traditional Chinese."""
    if profile in (None, "", "none"):
        return segments
    if OpenCC is None:
        raise ImportError("opencc-python-reimplemented is required. Install with: pip install opencc-python-reimplemented")

    converter = OpenCC(profile)
    converted: list[dict] = []
    for segment in segments:
        updated = dict(segment)
        for key in ("text", "text_zh"):
            if key in updated and updated[key]:
                updated[key] = converter.convert(str(updated[key]))
        converted.append(updated)
    return converted
