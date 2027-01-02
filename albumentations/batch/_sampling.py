"""Synchronization for batch samplers that replace the state of a CUDA generator."""

from __future__ import annotations

from functools import wraps
from threading import Lock, local
from typing import TYPE_CHECKING, TypeVar, TypeVarTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

_Args = TypeVarTuple("_Args")
_Result = TypeVar("_Result")


class _SamplingState(local):
    active = False


# A single handle may be shared across different operations.
_CUDA_SAMPLE_LOCK = Lock()
_sampling_state = _SamplingState()


def _cuda_sampling(draw: Callable[[*_Args], _Result]) -> Callable[[*_Args], _Result]:
    # Keep the native lock context and avoid a generator context manager on each short draw.
    @wraps(draw)
    def guarded(*args: *_Args) -> _Result:
        # A callback can reenter even with a distinct handle sharing the same state.
        if _sampling_state.active:
            raise RuntimeError("Reentrant CUDA sampling is not supported.")
        try:
            _sampling_state.active = True
            # CPython 3.11 traces a multiline with again before __exit__, outside its cleanup handler.
            with _CUDA_SAMPLE_LOCK: result = draw(*args)  # noqa: E701  # fmt: skip
            # Protect the normal reset too, in case an interrupt arrives just after unlock.
            _sampling_state.active = False
        except BaseException:
            _sampling_state.active = False
            raise
        return result

    return guarded


def _is_cuda_generator(generator: torch.Generator) -> bool:
    return isinstance(generator, torch.Generator) and generator.device.type == "cuda"


@_cuda_sampling
def _cuda_rand(size: tuple[int, ...], device: torch.device, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(size, generator=generator, device=device, dtype=torch.float32)


def _sample_uniform(size: tuple[int, ...], device: torch.device, generator: torch.Generator) -> torch.Tensor:
    if _is_cuda_generator(generator):
        return _cuda_rand(size, device, generator)
    return torch.rand(size, generator=generator, device=device, dtype=torch.float32)
