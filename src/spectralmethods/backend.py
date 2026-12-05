"""Device and dtype handling.

All numerical work in :mod:`spectralmethods` is done with :mod:`torch` tensors so that the same
code runs on CPU and GPU. The defaults are deliberately conservative:

* **dtype** ``torch.complex128``. The algorithms certify error bounds by computing smallest
  singular values of rectangular truncations; single precision is rarely sufficient.
* **device** ``"cpu"``. Consumer GPUs have very low float64 throughput (often 1/32 or 1/64 of
  float32), and batched complex128 SVD on such cards is typically *slower* than a multicore CPU.
  On data-centre GPUs (A100/H100 class) setting the device to ``"cuda"`` pays off for large
  batches of grid points.

Change the defaults globally with :func:`set_default_device` / :func:`set_default_dtype`, or
pass ``device=``/``dtype=`` to individual routines.

Examples
--------
>>> import spectralmethods as sm
>>> sm.set_default_device("cuda")      # doctest: +SKIP
>>> with sm.default_device("cpu"):     # temporary override
...     pass
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import numpy as np
import torch

__all__ = [
    "get_default_device",
    "set_default_device",
    "get_default_dtype",
    "set_default_dtype",
    "default_device",
    "float64_evaluation",
    "resolve",
    "real_dtype",
    "as_tensor",
    "to_numpy",
]

_DEVICE: torch.device = torch.device("cpu")
_DTYPE: torch.dtype = torch.complex128


def get_default_device() -> torch.device:
    """Return the device used when a routine is called without ``device=``."""
    return _DEVICE


def set_default_device(device: str | torch.device) -> None:
    """Set the default device (``"cpu"``, ``"cuda"``, ``"cuda:1"``, ...)."""
    global _DEVICE
    _DEVICE = torch.device(device)


def get_default_dtype() -> torch.dtype:
    """Return the default *complex* dtype (``torch.complex128`` unless changed)."""
    return _DTYPE


def set_default_dtype(dtype: torch.dtype) -> None:
    """Set the default complex dtype (``torch.complex64`` or ``torch.complex128``)."""
    global _DTYPE
    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError("default dtype must be torch.complex64 or torch.complex128")
    _DTYPE = dtype


@contextlib.contextmanager
def default_device(device: str | torch.device) -> Iterator[None]:
    """Context manager temporarily changing the default device."""
    global _DEVICE
    old = _DEVICE
    _DEVICE = torch.device(device)
    try:
        yield
    finally:
        _DEVICE = old


@contextlib.contextmanager
def float64_evaluation() -> Iterator[None]:
    """Context manager making ``torch.float64`` torch's default floating dtype temporarily.

    User callables (diagonals, matrix elements) receive integer index tensors, and expressions
    such as ``1.0 / (i + 1)`` then produce tensors of torch's default dtype, ``float32`` unless
    changed, silently rounding matrix elements to single precision. The operators evaluate such
    callables inside this context. It changes process-wide torch state for its duration, so it
    is not safe to evaluate operators from several threads at once with different defaults.
    """
    old = torch.get_default_dtype()
    if old == torch.float64:
        yield
        return
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def resolve(
    device: str | torch.device | None = None, dtype: torch.dtype | None = None
) -> tuple[torch.device, torch.dtype]:
    """Fill in ``None`` arguments with the global defaults."""
    return (
        torch.device(device) if device is not None else _DEVICE,
        dtype if dtype is not None else _DTYPE,
    )


def real_dtype(dtype: torch.dtype) -> torch.dtype:
    """Real dtype matching a complex dtype (``complex128 -> float64``)."""
    return {torch.complex128: torch.float64, torch.complex64: torch.float32}.get(dtype, dtype)


def as_tensor(
    x, *, device: str | torch.device | None = None, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Convert numbers, lists, numpy arrays or tensors to a tensor on the requested device."""
    device, dtype = resolve(device, dtype)
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), device=device).to(dtype)


def to_numpy(x) -> np.ndarray:
    """Convert a tensor (on any device) or array-like to a numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().resolve_conj().resolve_neg().numpy()
    return np.asarray(x)
