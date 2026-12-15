"""Sample and apply random erasing boxes for tensors with a leading batch axis."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from types import ModuleType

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
_TINY = torch.finfo(torch.float32).tiny


@dataclass(frozen=True)
class ErasingPlan:
    """One erased box per sample.

    `boxes` holds int32 rows of (top, bottom, left, right) with exclusive bottom and right; a sample that is not
    erased has an empty box. Applying a plan erases the intersection of each box with the image, so coordinates
    outside the image are clipped and a box entirely outside erases nothing.
    """

    boxes: torch.Tensor


def sample_erasing(
    *,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    generator: torch.Generator,
    scale: tuple[float, float] = (0.02, 0.33),
    ratio: tuple[float, float] = (0.3, 3.3),
    p: float = 0.5,
) -> ErasingPlan:
    """Draw one rectangle per sample, erased with probability `p`.

    Args:
        batch_size (int): Number of samples in the batch.
        height (int): Height of the images the plan will be applied to.
        width (int): Width of the images the plan will be applied to.
        device (torch.device): Device of the input batch and generator.
        generator (torch.Generator): Random generator used for every draw.
        scale (tuple[float, float]): Range of the erased area as a fraction of the image, drawn uniformly. Bounds must
            be at least the smallest normal float32, so the float32 sampling arithmetic cannot underflow.
            Defaults to (0.02, 0.33).
        ratio (tuple[float, float]): Range of the box aspect ratio (width over height), drawn log-uniformly.
            Bounds must lie between the smallest normal float32 and its reciprocal.
            Defaults to (0.3, 3.3).
        p (float): Probability that a sample is erased. Defaults to 0.5.

    Returns:
        ErasingPlan: One clipped box per sample, empty for samples that are not erased.

    Raises:
        ValueError: If the sizes, ranges or probability are invalid.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_erasing, sample_erasing
        >>> images = torch.ones(2, 1, 8, 8)
        >>> plan = sample_erasing(
        ...     batch_size=2, height=8, width=8, device=torch.device("cpu"), generator=torch.Generator(), p=1.0
        ... )
        >>> apply_erasing(images, plan).shape
        torch.Size([2, 1, 8, 8])

    """
    if batch_size < 1 or height < 1 or width < 1:
        raise ValueError("Erasing requires a positive batch size, image height and width.")
    if not (_TINY <= scale[0] <= scale[1] <= 1 and _TINY <= ratio[0] <= ratio[1] <= 1 / _TINY and 0 <= p <= 1):
        raise ValueError(
            "Erasing requires scale_min <= scale_max <= 1, ratio_min <= ratio_max, 0 <= p <= 1, and scale and ratio "
            f"bounds between {_TINY:.3g} and {1 / _TINY:.3g}."
        )
    draws = torch.rand((5, batch_size), generator=generator, device=device, dtype=torch.float32)
    area = height * width * (scale[0] + (scale[1] - scale[0]) * draws[0])
    aspect = torch.exp(math.log(ratio[0]) + (math.log(ratio[1]) - math.log(ratio[0])) * draws[1])
    box_height = (area / aspect).sqrt().round().clamp(1, height)
    box_width = (area * aspect).sqrt().round().clamp(1, width)
    top = (draws[2] * (height - box_height + 1)).floor().clamp_max(height - box_height)
    left = (draws[3] * (width - box_width + 1)).floor().clamp_max(width - box_width)
    boxes = torch.stack((top, top + box_height, left, left + box_width), dim=1)
    return ErasingPlan((boxes * (draws[4] < p).unsqueeze(1)).to(torch.int32))


@torch.no_grad()
def apply_erasing(values: torch.Tensor, plan: ErasingPlan, *, fill: float = 0.0) -> torch.Tensor:
    """Replace each sample's box with a constant.

    Erasing runs outside autograd and leaves the input untouched.

    Args:
        values (torch.Tensor): Tensor shaped [B, ..., H, W] with at least three dimensions, such as BHW, BCHW or BCDHW.
        plan (ErasingPlan): One box per sample on the input device.
        fill (float): Replacement value, converted to the input dtype. Integer inputs require an integer inside the
            dtype range and floating inputs a finite value within the dtype's maximum. Defaults to 0.

    Returns:
        torch.Tensor: A tensor with the input shape and dtype.

    Raises:
        ValueError: If the input has fewer than three dimensions, the plan length differs from the batch size,
            or the fill value does not fit the dtype.

    Examples:
        >>> import torch
        >>> from albumentations.batch import ErasingPlan, apply_erasing
        >>> images = torch.ones(2, 2, 3, dtype=torch.uint8)
        >>> plan = ErasingPlan(torch.tensor([[0, 1, 0, 2], [0, 0, 0, 0]], dtype=torch.int32))
        >>> apply_erasing(images, plan, fill=7).tolist()
        [[[7, 7, 1], [1, 1, 1]], [[1, 1, 1], [1, 1, 1]]]

    """
    if values.ndim < _MIN_SPATIAL_DIMENSIONS or len(values) != len(plan.boxes):
        raise ValueError("Erasing needs a [B, ..., H, W] batch and a plan with one box per sample.")
    fill_value = _convert_fill(fill, values)
    values = values.detach()
    if (fused := _erase_with_cuda(values, plan, fill_value)) is not None:
        return fused
    result = values.clone()
    height, width = values.shape[-2:]
    for row, (top, bottom, left, right) in enumerate(plan.boxes.tolist()):
        rows, columns = slice(max(top, 0), min(bottom, height)), slice(max(left, 0), min(right, width))
        if rows.stop > rows.start and columns.stop > columns.start:
            result[row, ..., rows, columns] = fill_value
    return result


def _convert_fill(fill: float, values: torch.Tensor) -> torch.Tensor:
    """Convert the fill once, rejecting finite values the dtype cannot represent."""
    dtype = values.dtype
    if dtype.is_floating_point:
        fits = not math.isfinite(fill) or abs(fill) <= torch.finfo(dtype).max
    elif dtype is torch.bool or dtype.is_complex:
        fits = False
    else:
        bounds = torch.iinfo(dtype)
        fits = float(fill).is_integer() and bounds.min <= fill <= bounds.max
    if not fits:
        raise ValueError(f"Erasing fill {fill!r} does not fit dtype {dtype}.")
    return torch.tensor([fill], dtype=dtype, device=values.device)


@cache
def _cuda_erasing_module(device: torch.device) -> ModuleType | None:
    if sys.platform != "linux" or torch.version.cuda is None or torch.cuda.get_device_capability(device) < (8, 0):
        return None
    try:
        from . import _erasing_cuda
    except ImportError:
        return None
    else:
        return _erasing_cuda


def _erase_with_cuda(values: torch.Tensor, plan: ErasingPlan, fill: torch.Tensor) -> torch.Tensor | None:
    """Erase every box in one fused kernel when the layout allows, else return None."""
    boxes = plan.boxes
    if not (
        values.is_cuda
        and values.dtype in _CUDA_DTYPES
        and 0 < len(values) <= _MAX_CUDA_BATCH_SIZE
        and values.numel() > 0
        and values.is_contiguous()
        and boxes.device == values.device
        and boxes.shape == (len(values), 4)
        and boxes.dtype is torch.int32
        and boxes.is_contiguous()
    ):
        return None
    module = _cuda_erasing_module(values.device)
    if module is None:
        return None
    try:
        return module.erase(values, boxes, fill)
    except module.COMPILATION_ERRORS:
        return None


__all__ = ["ErasingPlan", "apply_erasing", "sample_erasing"]
