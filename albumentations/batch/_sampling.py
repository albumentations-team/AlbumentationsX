"""Synchronization for batch samplers that replace the state of a CUDA generator."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock, local
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

# A single handle may be shared across different operations.
_CUDA_SAMPLE_LOCK = Lock()
_sampling_state = local()


@contextmanager
def _cuda_sampling_lock() -> Iterator[None]:
    # A PyTorch callback can reenter on this thread, even with a distinct handle sharing the same state.
    if getattr(_sampling_state, "active", False):
        raise RuntimeError("Reentrant CUDA sampling is not supported.")
    try:
        _sampling_state.active = True
        with _CUDA_SAMPLE_LOCK:
            yield
    finally:
        _sampling_state.active = False
