"""Shared generator validation and synchronization for batch samplers."""

from __future__ import annotations

from functools import wraps
from threading import Lock, local
from typing import TYPE_CHECKING, TypeVar, TypeVarTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

_Args = TypeVarTuple("_Args")
_Result = TypeVar("_Result")


def _resolve_device(device: torch.device | str, generator: torch.Generator) -> torch.device:
    if not isinstance(generator, torch.Generator):
        raise TypeError("Sampling requires a private torch.Generator.")
    if not isinstance(device, (torch.device, str)):
        raise TypeError("Expected a device string or torch.device.")
    try:
        target = torch.device(device)
    except RuntimeError as error:
        raise ValueError("Invalid device specification.") from error
    if target.type not in {"cpu", "cuda"} or target.type != generator.device.type:
        raise ValueError("The generator must be on the requested CPU or CUDA device.")
    if target.type == "cpu" and target.index is not None:
        raise ValueError("Use an unindexed CPU device.")
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    # torch.device can narrow the requested ordinal before comparing devices.
    if isinstance(device, str) and ":" in device and device != str(target):
        raise ValueError("Invalid device ordinal.")
    actual = generator.device
    if actual.type == "cuda" and actual.index is None:
        actual = torch.device("cuda", torch.cuda.current_device())
    if target != actual:
        raise ValueError("The generator device must match the requested device exactly.")
    return target


def _sampling_device(device: torch.device | str, generator: torch.Generator) -> torch.device:
    """Require a private generator on exactly the requested CPU or CUDA device."""
    # An exact device match needs no parsing or current-device lookup.
    if (
        type(device) is torch.device
        and type(generator) is torch.Generator
        and device == generator.device
        and ((device.type == "cpu" and device.index is None) or (device.type == "cuda" and device.index is not None))
    ):
        target = device
    else:
        target = _resolve_device(device, generator)
    if generator is torch.default_generator or (
        target.type == "cuda"
        and target.index is not None
        and torch.cuda.default_generators
        and generator is torch.cuda.default_generators[target.index]
    ):
        raise ValueError("Sampling requires a private torch.Generator. Default generators are global.")
    return target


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
