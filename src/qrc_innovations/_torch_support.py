from __future__ import annotations

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover - exercised when torch missing
    torch = None
    nn = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


TORCH_AVAILABLE = torch is not None


def require_torch():
    if torch is None:
        raise ModuleNotFoundError(
            "PyTorch is required for the learned-feedback QRC path. "
            "Install the optional 'hybrid' dependency first."
        ) from _TORCH_IMPORT_ERROR
    return torch
