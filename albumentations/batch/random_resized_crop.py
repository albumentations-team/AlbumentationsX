"""Sample and apply per-sample random resized crops for collated image batches."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch

from ._capture import is_captured
from ._sampling import _sample_uniform

if TYPE_CHECKING:
    from types import ModuleType

_DTYPES = frozenset({torch.uint8, torch.float16, torch.float32})
_IMAGE_RANK = 4
_BOX_FIELDS = 4
_TINY = torch.finfo(torch.float32).tiny
_MAX_CUDA_BATCH_SIZE = 2**16 - 1


@dataclass(frozen=True)
class RandomResizedCropPlan:
    """One crop box per sample.

    `boxes` is an int32 tensor of shape (B, 4) holding (top, left, height, width) in pixels. Applying a plan crops the
    intersection of the box with the image, so a box reaching outside the image is clipped to it, then resizes it with
    bilinear interpolation that repeats the border pixels of the crop.
    """

    boxes: torch.Tensor


def sample_random_resized_crop(
    *,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    generator: torch.Generator,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (3 / 4, 4 / 3),
    p: float = 1.0,
) -> RandomResizedCropPlan:
    """Draw one crop box per sample.

    Args:
        batch_size (int): Number of samples in the batch.
        height (int): Height of the images the plan will be applied to.
        width (int): Width of the images the plan will be applied to.
        device (torch.device): Device of the input batch and generator.
        generator (torch.Generator): Random generator used for every draw.
        scale (tuple[float, float]): Range of the crop area as a fraction of the image, drawn uniformly. Bounds must
            be between the smallest normal float32 and 1. Defaults to (0.08, 1.0).
        ratio (tuple[float, float]): Range of the box aspect ratio (width over height), drawn log-uniformly. Bounds
            must lie between the smallest normal float32 and its reciprocal. Defaults to (3 / 4, 4 / 3).
        p (float): Probability that a sample is cropped; other samples use the whole image, so they are only resized.
            Defaults to 1.

    Returns:
        RandomResizedCropPlan: One box per sample. A box that would not fit the image is clamped to the image size.

    Raises:
        ValueError: If the sizes, ranges or probability are invalid.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_random_resized_crop, sample_random_resized_crop
        >>> images = torch.rand(2, 3, 16, 16)
        >>> plan = sample_random_resized_crop(
        ...     batch_size=2, height=16, width=16, device=torch.device("cpu"), generator=torch.Generator()
        ... )
        >>> apply_random_resized_crop(images, plan, size=(8, 8)).shape
        torch.Size([2, 3, 8, 8])

    """
    if batch_size < 1 or height < 1 or width < 1:
        raise ValueError("Random resized crop requires a positive batch size, image height and width.")
    if not (_TINY <= scale[0] <= scale[1] <= 1 and _TINY <= ratio[0] <= ratio[1] <= 1 / _TINY and 0 <= p <= 1):
        raise ValueError(
            "Random resized crop requires scale_min <= scale_max <= 1, ratio_min <= ratio_max, 0 <= p <= 1, and scale "
            f"and ratio bounds between {_TINY:.3g} and {1 / _TINY:.3g}."
        )
    draws = _sample_uniform((5, batch_size), device, generator)
    area = height * width * (scale[0] + (scale[1] - scale[0]) * draws[0])
    aspect = torch.exp(math.log(ratio[0]) + (math.log(ratio[1]) - math.log(ratio[0])) * draws[1])
    box_height = (area / aspect).sqrt().round().clamp(1, height)
    box_width = (area * aspect).sqrt().round().clamp(1, width)
    top = (draws[2] * (height - box_height + 1)).floor().clamp_max(height - box_height)
    left = (draws[3] * (width - box_width + 1)).floor().clamp_max(width - box_width)
    cropped = draws[4] < p
    sampled = torch.stack((top, left, box_height, box_width), dim=1).to(torch.int32)
    full = torch.tensor([0, 0, height, width], dtype=torch.int32, device=device)
    return RandomResizedCropPlan(torch.where(cropped.unsqueeze(1), sampled, full))


@torch.no_grad()
def apply_random_resized_crop(
    values: torch.Tensor,
    plan: RandomResizedCropPlan,
    size: tuple[int, int],
) -> torch.Tensor:
    """Crop each sample to its box and resize it to `size` with bilinear interpolation.

    Sample positions use half-pixel centers and are clamped to the crop, without antialiasing, like
    `cv2.resize(..., interpolation=cv2.INTER_LINEAR)` on the cropped region; arithmetic is float32 and uint8 results
    are rounded half up. The input is left untouched.

    Args:
        values (torch.Tensor): uint8, float16 or float32 tensor shaped [B, C, H, W].
        plan (RandomResizedCropPlan): One int32 (top, left, height, width) box per sample on the input device.
        size (tuple[int, int]): Output (height, width).

    Returns:
        torch.Tensor: A tensor shaped [B, C, size[0], size[1]] with the input dtype.

    Raises:
        ValueError: If the dtype or rank is unsupported, the plan is malformed or the size is not positive.

    Examples:
        >>> import torch
        >>> from albumentations.batch import RandomResizedCropPlan, apply_random_resized_crop
        >>> images = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        >>> plan = RandomResizedCropPlan(torch.tensor([[0, 0, 2, 2]], dtype=torch.int32))
        >>> apply_random_resized_crop(images, plan, size=(1, 1)).tolist()
        [[[[2.5]]]]

    """
    boxes = plan.boxes
    if (
        values.dtype not in _DTYPES
        or values.ndim != _IMAGE_RANK
        or boxes.shape != (values.shape[0], _BOX_FIELDS)
        or boxes.dtype is not torch.int32
        or min(size) < 1
    ):
        raise ValueError(
            "Random resized crop needs a uint8, float16 or float32 [B, C, H, W] batch, an int32 (B, 4) box plan "
            "and a positive output size."
        )
    if values.size(2) < 1 or values.size(3) < 1:
        raise ValueError("Random resized crop needs images with a positive height and width.")
    values = values.detach()
    if values.numel() == 0:
        return torch.empty((values.shape[0], values.size(1), *size), dtype=values.dtype, device=values.device)
    boxes = boxes.to(values.device).contiguous()
    if (fused := _resize_with_cuda(values, boxes, size)) is not None:
        return fused
    return _resize(values, boxes, size)


def _crop_bounds(boxes: torch.Tensor, image_size: tuple[int, int]) -> tuple[torch.Tensor, ...]:
    """Return int64 (top, left, bottom, right) rows clipped to the image, each crop at least one pixel."""
    height, width = image_size
    top, left, box_height, box_width = boxes.long().unbind(dim=1)
    bottom, right = top + box_height, left + box_width
    top, left = top.clamp(0, height - 1), left.clamp(0, width - 1)
    return top, left, bottom.clamp(max=height).maximum(top + 1), right.clamp(max=width).maximum(left + 1)


def _resize(values: torch.Tensor, boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinear gather in float32, with the operation order of the fused kernel."""
    batch_size = values.shape[0]
    top, left, bottom, right = _crop_bounds(boxes, (values.size(-2), values.size(-1)))
    step_y, step_x = (bottom - top).float() * (1.0 / size[0]), (right - left).float() * (1.0 / size[1])
    rows = torch.arange(size[0], device=values.device, dtype=torch.float32)
    columns = torch.arange(size[1], device=values.device, dtype=torch.float32)
    source_y = torch.minimum(
        torch.clamp_min((rows[None] + 0.5) * step_y[:, None] - 0.5, 0.0), (bottom - 1 - top).float()[:, None]
    )
    source_x = torch.minimum(
        torch.clamp_min((columns[None] + 0.5) * step_x[:, None] - 0.5, 0.0), (right - 1 - left).float()[:, None]
    )
    offset_y, offset_x = source_y.long(), source_x.long()
    y0, x0 = top[:, None] + offset_y, left[:, None] + offset_x
    y1 = torch.minimum(y0 + 1, (bottom - 1)[:, None])
    x1 = torch.minimum(x0 + 1, (right - 1)[:, None])
    fraction_y = (source_y - offset_y.float())[:, None, :, None]
    fraction_x = (source_x - offset_x.float())[:, None, None, :]
    batch = torch.arange(batch_size, device=values.device)[:, None, None]

    def pixel(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return values[batch, :, y[:, :, None], x[:, None, :]].permute(0, 3, 1, 2).float()

    upper = pixel(y0, x0) * (1.0 - fraction_x) + pixel(y0, x1) * fraction_x
    lower = pixel(y1, x0) * (1.0 - fraction_x) + pixel(y1, x1) * fraction_x
    result = upper * (1.0 - fraction_y) + lower * fraction_y
    if values.dtype is torch.uint8:
        result = result + 0.5
    return result.to(values.dtype)


@cache
def _cuda_module(device: torch.device) -> ModuleType | None:
    if sys.platform != "linux" or torch.version.cuda is None or torch.cuda.get_device_capability(device) < (8, 0):
        return None
    try:
        from . import _random_resized_crop_cuda
    except ImportError:
        return None
    else:
        return _random_resized_crop_cuda


def _resize_with_cuda(values: torch.Tensor, boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor | None:
    """Crop and resize every sample in one fused kernel when the layout allows, else return None."""
    if not (
        values.is_cuda and 0 < values.shape[0] <= _MAX_CUDA_BATCH_SIZE and values.is_contiguous() and not is_captured()
    ):
        return None
    module = _cuda_module(values.device)
    if module is None:
        return None
    try:
        return module.random_resized_crop(values, boxes, size)
    except module.COMPILATION_ERRORS:
        return None


__all__ = ["RandomResizedCropPlan", "apply_random_resized_crop", "sample_random_resized_crop"]
