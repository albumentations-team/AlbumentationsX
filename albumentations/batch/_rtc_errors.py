"""Shared runtime compiler and CUDA module setup errors for batch kernels."""

import errno

import torch

# Status codes from CUDA 13.2 nvrtc.h and cuda.h.
_NVRTC_OUT_OF_MEMORY = 1
_NVRTC_SETUP_UNAVAILABLE = frozenset({2, 3, 5, 6, 7, 11})
_CUDA_OUT_OF_MEMORY = 2
_CUDA_SETUP_UNAVAILABLE = frozenset({3, 4, 34, 36, 100, 101, 200, 209, 218, 221, 222, 223, 302, 303, 500, 804})
_POSIX_LOADER_OOM_FRAGMENTS = (
    "cannot allocate",
    "out of memory",
    "not enough memory",
    "not enough space",
    "memory allocation failed",
)


def _is_allocation_error(error: OSError) -> bool:
    # A dynamic loader may give only a diagnostic string, without a POSIX errno.
    if error.errno == errno.ENOMEM or getattr(error, "winerror", None) in {8, 14, 1455}:
        return True
    message = str(error).lower()
    return any(fragment in message for fragment in _POSIX_LOADER_OOM_FRAGMENTS)


class _RtcSetupError(RuntimeError):
    """Recoverable NVRTC or CUDA driver setup, compilation, or module-loading failure."""


def _check_nvrtc(status: int, operation: str) -> None:
    if not status:
        return
    if status == _NVRTC_OUT_OF_MEMORY:
        raise MemoryError(f"GPU batch {operation} failed with NVRTC out-of-memory status {status}")
    if status in _NVRTC_SETUP_UNAVAILABLE:
        raise _RtcSetupError(f"GPU batch {operation} failed with NVRTC status {status}")
    raise RuntimeError(f"GPU batch {operation} failed with NVRTC status {status}")


def _check_cuda_setup(status: int, operation: str) -> None:
    if not status:
        return
    if status == _CUDA_OUT_OF_MEMORY:
        raise torch.cuda.OutOfMemoryError(f"GPU batch {operation} failed with CUDA out-of-memory status {status}")
    if status in _CUDA_SETUP_UNAVAILABLE:
        raise _RtcSetupError(f"GPU batch {operation} failed with CUDA status {status}")
    raise RuntimeError(f"GPU batch {operation} failed with CUDA status {status}")
