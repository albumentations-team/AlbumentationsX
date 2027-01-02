"""Sample and apply per-sample D4 symmetries (rotations and reflections) for batches of square images."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Literal, get_args

import torch

from ._capture import is_captured
from ._sampling import _sample_uniform

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

D4Element = Literal["e", "r90", "r180", "r270", "v", "hvt", "h", "t"]
D4_ELEMENTS: tuple[D4Element, ...] = get_args(D4Element)
_CUDA_DTYPES = frozenset(
    {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    }
)
_MIN_SPATIAL_DIMENSIONS = 3
_MAX_CUDA_BATCH_SIZE = 2**16 - 1


@dataclass(frozen=True)
class D4Plan:
    """One D4 group element per sample, as an integer tensor of shape (B,).

    Values index `D4_ELEMENTS`: e, r90, r180, r270, v, hvt, h, t, the order of `A.D4`; 0 leaves a sample unchanged.
    """

    elements: torch.Tensor


def sample_d4(
    *,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    elements: Sequence[D4Element] = D4_ELEMENTS,
    p: float = 1.0,
) -> D4Plan:
    """Draw one symmetry per sample, uniformly from `elements`, applied with probability `p`.

    Args:
        batch_size (int): Number of samples in the batch.
        device (torch.device): Device of the input batch and generator.
        generator (torch.Generator): Random generator used for every draw.
        elements (Sequence[D4Element]): Group elements to draw from. Use ("e", "r90", "r180", "r270") for random
            90-degree rotations. Defaults to all eight D4 elements.
        p (float): Probability that a sample is transformed; other samples keep the identity. Defaults to 1.

    Returns:
        D4Plan: One element index per sample.

    Raises:
        ValueError: If the batch size, elements or probability are invalid.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_d4, sample_d4
        >>> images = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
        >>> plan = sample_d4(batch_size=2, device=torch.device("cpu"), generator=torch.Generator())
        >>> apply_d4(images, plan).shape
        torch.Size([2, 1, 2, 2])

    """
    if batch_size < 1 or not elements or any(element not in D4_ELEMENTS for element in elements):
        raise ValueError(f"D4 requires a positive batch size and a non-empty subset of {D4_ELEMENTS}.")
    if not 0 <= p <= 1:
        raise ValueError("D4 requires 0 <= p <= 1.")
    choices = torch.tensor([D4_ELEMENTS.index(element) for element in elements], device=device)
    draws = _sample_uniform((2, batch_size), device, generator)
    picked = choices[(draws[0] * len(choices)).long().clamp_max(len(choices) - 1)]
    return D4Plan(torch.where(draws[1] < p, picked, torch.zeros_like(picked)))


_TRANSFORMS: tuple[Callable[[torch.Tensor], torch.Tensor], ...] = (
    lambda values: values,
    lambda values: values.rot90(1, (-2, -1)),
    lambda values: values.rot90(2, (-2, -1)),
    lambda values: values.rot90(3, (-2, -1)),
    lambda values: values.flip(-2),
    lambda values: values.rot90(2, (-2, -1)).transpose(-2, -1),
    lambda values: values.flip(-1),
    lambda values: values.transpose(-2, -1),
)


@torch.no_grad()
def apply_d4(values: torch.Tensor, plan: D4Plan) -> torch.Tensor:
    """Apply each sample's D4 symmetry to the last two axes.

    The transform leaves the input untouched and returns a tensor of the same shape and dtype; element semantics match
    `A.D4`.

    Args:
        values (torch.Tensor): Tensor shaped [B, ..., H, W] with H equal to W and at least three dimensions.
        plan (D4Plan): One element index per sample on the input device.

    Returns:
        torch.Tensor: The transformed batch.

    Raises:
        ValueError: If the images are not square, the input has fewer than three dimensions or the plan length differs
            from the batch size, and, on the CPU and other fallback paths, if an element index is outside 0..7.

    Note:
        On the fused CUDA path an element index outside 0..7 does not raise `ValueError`: checking it on the host would
        synchronize the stream, so the kernel reports it through a device-side assertion that surfaces as a CUDA
        `RuntimeError` at the next synchronization.
        Under tracing, `vmap` or `torch.compile` indices cannot be checked; such a sample stays unchanged.

    Examples:
        >>> import torch
        >>> from albumentations.batch import D4Plan, apply_d4
        >>> images = torch.arange(8).reshape(2, 1, 2, 2)
        >>> apply_d4(images, D4Plan(torch.tensor([1, 6]))).tolist()
        [[[[1, 3], [0, 2]]], [[[5, 4], [7, 6]]]]

    """
    elements = plan.elements
    if (
        values.ndim < _MIN_SPATIAL_DIMENSIONS
        or values.size(-1) != values.size(-2)
        or elements.shape != (values.shape[0],)
        or elements.dtype.is_floating_point
        or elements.dtype is torch.bool
    ):
        raise ValueError("D4 needs a square [B, ..., H, W] batch and one integer element per sample.")
    values = values.detach()
    if is_captured():
        return _d4_captured(values, elements.to(values.device))
    if (fused := _d4_with_cuda(values, elements)) is not None:
        return fused
    present = elements.unique().tolist()
    if any(not 0 <= element < len(D4_ELEMENTS) for element in present):
        raise ValueError(f"D4 element indices must lie in [0, {len(D4_ELEMENTS)}).")
    result = values.clone()
    for element in present:
        if element:
            rows = (elements == element).nonzero(as_tuple=True)[0]
            result[rows] = _TRANSFORMS[element](values[rows])
    return result


def _d4_captured(values: torch.Tensor, elements: torch.Tensor) -> torch.Tensor:
    """Select every sample's symmetry with tensor operations, which a graph replays for new elements."""
    shape = (-1,) + (1,) * (values.ndim - 1)
    result = values
    for element, transform in enumerate(_TRANSFORMS[1:], start=1):
        result = torch.where((elements == element).view(shape), transform(values), result)
    return result


@cache
def _cuda_module(device: torch.device) -> ModuleType | None:
    if sys.platform != "linux" or torch.version.cuda is None or torch.cuda.get_device_capability(device) < (8, 0):
        return None
    try:
        from . import _d4_cuda
    except ImportError:
        return None
    else:
        return _d4_cuda


def _d4_with_cuda(values: torch.Tensor, elements: torch.Tensor) -> torch.Tensor | None:
    """Transform every sample in one fused gather kernel when the layout allows, else return None."""
    if not (
        values.is_cuda
        and values.dtype in _CUDA_DTYPES
        and 0 < values.shape[0] <= _MAX_CUDA_BATCH_SIZE
        and values.numel() > 0
        and values.is_contiguous()
        and elements.device == values.device
        and elements.is_contiguous()
    ):
        return None
    module = _cuda_module(values.device)
    if module is None:
        return None
    try:
        return module.d4(values, elements)
    except module.COMPILATION_ERRORS:
        return None


__all__ = ["D4_ELEMENTS", "D4Element", "D4Plan", "apply_d4", "sample_d4"]
