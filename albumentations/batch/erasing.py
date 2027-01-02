"""Sample and apply random erasing boxes for tensors with a leading batch axis."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch

from ._boxes import box_mask
from ._capture import is_captured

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
_BOX_FIELDS = 4
_FLAT_BOX_RANK = 2
_TINY = torch.finfo(torch.float32).tiny


@dataclass(frozen=True)
class ErasingPlan:
    """The erased boxes of every sample.

    `boxes` is int32 shaped (B, 4) for one box per sample or (B, K, 4) for K boxes per sample, each row being
    (top, bottom, left, right) with exclusive bottom and right; unused boxes are empty. Applying a plan erases
    the intersection of each box with the image, so coordinates outside the image are clipped and a box entirely
    outside erases nothing.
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
            be at least the smallest normal float32, so the area and aspect draws never become zero.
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


def sample_coarse_dropout(
    *,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    generator: torch.Generator,
    num_holes: tuple[int, int] = (1, 8),
    hole_height: tuple[float, float] = (0.05, 0.25),
    hole_width: tuple[float, float] = (0.05, 0.25),
    p: float = 0.5,
) -> ErasingPlan:
    """Draw several rectangular holes per sample, applied with probability `p`.

    Args:
        batch_size (int): Number of samples in the batch.
        height (int): Height of the images the plan will be applied to.
        width (int): Width of the images the plan will be applied to.
        device (torch.device): Device of the input batch and generator.
        generator (torch.Generator): Random generator used for every draw.
        num_holes (tuple[int, int]): Inclusive range of holes per sample. Defaults to (1, 8).
        hole_height (tuple[float, float]): Range of hole heights as a fraction of the image height, drawn uniformly.
            Defaults to (0.05, 0.25).
        hole_width (tuple[float, float]): Range of hole widths as a fraction of the image width, drawn uniformly.
            Defaults to (0.05, 0.25).
        p (float): Probability that a sample receives holes. Defaults to 0.5.

    Returns:
        ErasingPlan: Boxes shaped (B, num_holes[1], 4) clipped to the image; holes beyond a sample's count are empty
        and holes may overlap.

    Raises:
        ValueError: If the sizes, ranges or probability are invalid.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_erasing, sample_coarse_dropout
        >>> images = torch.ones(2, 1, 8, 8)
        >>> plan = sample_coarse_dropout(
        ...     batch_size=2, height=8, width=8, device=torch.device("cpu"), generator=torch.Generator(), p=1.0
        ... )
        >>> apply_erasing(images, plan).shape
        torch.Size([2, 1, 8, 8])

    """
    if batch_size < 1 or height < 1 or width < 1:
        raise ValueError("Coarse dropout requires a positive batch size, image height and width.")
    if not (
        1 <= num_holes[0] <= num_holes[1]
        and 0 < hole_height[0] <= hole_height[1] <= 1
        and 0 < hole_width[0] <= hole_width[1] <= 1
        and 0 <= p <= 1
    ):
        raise ValueError(
            "Coarse dropout requires 1 <= min_holes <= max_holes, 0 < min_size <= max_size <= 1 for both hole "
            "sizes, and 0 <= p <= 1."
        )
    max_holes = num_holes[1]
    draws = torch.rand((6, batch_size, max_holes), generator=generator, device=device, dtype=torch.float32)
    counts = (draws[0, :, 0] * (num_holes[1] - num_holes[0] + 1)).floor().clamp_max(num_holes[1] - num_holes[0])
    counts = counts + num_holes[0]
    box_height = (height * (hole_height[0] + (hole_height[1] - hole_height[0]) * draws[1])).round().clamp(1, height)
    box_width = (width * (hole_width[0] + (hole_width[1] - hole_width[0]) * draws[2])).round().clamp(1, width)
    top = (draws[3] * (height - box_height + 1)).floor().clamp_max(height - box_height)
    left = (draws[4] * (width - box_width + 1)).floor().clamp_max(width - box_width)
    boxes = torch.stack((top, top + box_height, left, left + box_width), dim=-1)
    active = (torch.arange(max_holes, device=device) < counts.unsqueeze(1)) & (draws[5, :, :1] < p)
    return ErasingPlan((boxes * active.unsqueeze(-1)).to(torch.int32))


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
        ValueError: If the input has fewer than three dimensions, the plan has the wrong shape or length,
            or the fill value does not fit the dtype.

    Examples:
        >>> import torch
        >>> from albumentations.batch import ErasingPlan, apply_erasing
        >>> images = torch.ones(2, 2, 3, dtype=torch.uint8)
        >>> plan = ErasingPlan(torch.tensor([[0, 1, 0, 2], [0, 0, 0, 0]], dtype=torch.int32))
        >>> apply_erasing(images, plan, fill=7).tolist()
        [[[7, 7, 1], [1, 1, 1]], [[1, 1, 1], [1, 1, 1]]]

    """
    boxes = plan.boxes
    if (
        values.ndim < _MIN_SPATIAL_DIMENSIONS
        or len(values) != len(boxes)
        or boxes.ndim not in (2, 3)
        or boxes.shape[-1] != _BOX_FIELDS
    ):
        raise ValueError("Erasing needs a [B, ..., H, W] batch and a plan with boxes shaped (B, 4) or (B, K, 4).")
    if boxes.ndim == _FLAT_BOX_RANK:
        boxes = boxes.unsqueeze(1)
    fill_value = _convert_fill(fill, values)
    values = values.detach()
    if is_captured():
        return torch.where(box_mask(boxes, values), fill_value, values)
    if (fused := _erase_with_cuda(values, boxes, fill_value)) is not None:
        return fused
    result = values.clone()
    height, width = values.shape[-2:]
    for row, sample_boxes in enumerate(boxes.tolist()):
        for top, bottom, left, right in sample_boxes:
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


def _erase_with_cuda(values: torch.Tensor, boxes: torch.Tensor, fill: torch.Tensor) -> torch.Tensor | None:
    """Erase every box in one fused kernel when the layout allows, else return None."""
    if not (
        values.is_cuda
        and values.dtype in _CUDA_DTYPES
        and 0 < len(values) <= _MAX_CUDA_BATCH_SIZE
        and values.numel() > 0
        and values.is_contiguous()
        and boxes.device == values.device
        and boxes.size(1) > 0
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


__all__ = ["ErasingPlan", "apply_erasing", "sample_coarse_dropout", "sample_erasing"]
