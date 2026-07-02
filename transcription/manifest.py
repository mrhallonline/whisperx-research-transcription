"""Run manifest helpers for reproducible research transcription."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def create_manifest(settings: dict[str, Any], audio_files: list[str], output_folder: str) -> dict[str, Any]:
    """Create an initial manifest for a transcription run."""
    return {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "settings": settings,
        "input_files": audio_files,
        "output_folder": output_folder,
        "results": [],
        "errors": [],
    }


def append_result(manifest: dict[str, Any], result: dict[str, Any]) -> None:
    """Append a successful file result."""
    manifest["results"].append(result)


def append_error(manifest: dict[str, Any], audio_file: str, error: str) -> None:
    """Append a failed file result."""
    manifest["errors"].append({"file": audio_file, "error": error})


def finalize_manifest(manifest: dict[str, Any]) -> None:
    """Mark the manifest complete."""
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()


def save_manifest(manifest: dict[str, Any], output_folder: str, name: str = "run_manifest.json") -> str:
    """Write manifest JSON to the output folder."""
    path = Path(output_folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return str(path)
