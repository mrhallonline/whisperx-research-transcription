"""Hardware detection and compute defaults for WhisperX / FunASR pipelines."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved runtime device settings."""

    device: str
    compute_type: str
    has_cuda: bool
    has_mps: bool
    device_label: str
    note: str = ""


def detect_device(preferred_compute_type: str | None = None) -> DeviceInfo:
    """Pick the best supported device and compute type for faster-whisper/WhisperX."""
    if torch.cuda.is_available():
        compute_type = preferred_compute_type or "float16"
        name = torch.cuda.get_device_name(0)
        return DeviceInfo(
            device="cuda",
            compute_type=compute_type,
            has_cuda=True,
            has_mps=False,
            device_label=f"CUDA GPU ({name})",
        )

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return DeviceInfo(
            device="cpu",
            compute_type=preferred_compute_type or "int8",
            has_cuda=False,
            has_mps=True,
            device_label="Apple Silicon (CPU fallback)",
            note=(
                "Apple Silicon detected, but WhisperX/faster-whisper does not run on MPS yet. "
                "Using CPU with int8 quantization. Expect slower processing than on NVIDIA GPUs."
            ),
        )

    return DeviceInfo(
        device="cpu",
        compute_type=preferred_compute_type or "int8",
        has_cuda=False,
        has_mps=False,
        device_label="CPU",
        note="No GPU detected. Processing will be slower; consider using a smaller model.",
    )


def describe_runtime() -> str:
    """Human-readable runtime summary for setup checks."""
    info = detect_device()
    lines = [f"Device: {info.device_label}", f"Compute type: {info.compute_type}"]
    if info.note:
        lines.append(info.note)
    lines.append(f"PyTorch: {torch.__version__}")
    if info.has_cuda:
        lines.append(f"CUDA runtime: {torch.version.cuda}")
    return "\n".join(lines)
