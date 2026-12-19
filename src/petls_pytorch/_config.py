"""Validation helpers for object-local device and dtype configuration."""

from typing import cast

import torch

DEFAULT_DTYPE = torch.float64


def resolve_device(
    device: str | torch.device | None = None, *, device_type: str | torch.device | None = None
) -> torch.device:
    """Resolve one device selection without changing PyTorch's process settings."""
    if device is not None and device_type is not None:
        raise TypeError("Specify either device_type or device, not both")
    selected = device_type if device_type is not None else device
    if selected is None or (isinstance(selected, str) and selected == "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    message = "Expected 'auto', 'cpu', 'cuda', 'cuda:N' or a CPU/CUDA torch.device"
    if not isinstance(selected, (str, torch.device)):
        raise TypeError(message)
    try:
        resolved = torch.device(selected)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(message) from exc
    # PyTorch can silently wrap large string indices (e.g. cuda:256 to cuda:0).
    if isinstance(selected, str) and str(resolved) != selected:
        raise ValueError(f"Invalid device index in {selected!r}")
    if resolved.type == "cpu":
        return torch.device("cpu")
    if resolved.type != "cuda":
        raise ValueError(message)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use device_type='auto' or 'cpu'.")
    index = torch.cuda.current_device() if resolved.index is None else resolved.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable. Check torch.cuda.device_count().")
    return torch.device("cuda", index)


def resolve_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
    """Resolve an object-local floating-point dtype."""
    if dtype is None:
        return DEFAULT_DTYPE
    if isinstance(dtype, str):
        try:
            dtype = cast(torch.dtype, getattr(torch, dtype))
        except AttributeError as exc:
            raise ValueError(f"Unknown torch dtype: {dtype!r}") from exc
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("PETLS supports torch.float32 and torch.float64")
    return dtype
