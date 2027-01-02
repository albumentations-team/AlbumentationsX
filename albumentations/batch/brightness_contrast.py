"""Sample and apply per-sample brightness and contrast factors for a collated image batch."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch

from ._capture import is_captured

if TYPE_CHECKING:
    from types import ModuleType

_DTYPES = frozenset({torch.uint8, torch.float16, torch.float32})
_IMAGE_RANK = 4
_MASK_RANK = 3
_RGB_CHANNELS = 3
_GRAY_WEIGHTS = (0.299, 0.587, 0.114)
_MAX_CUDA_BATCH_SIZE = 2**16 - 1
_FLOAT32_MAX = torch.finfo(torch.float32).max


@dataclass(frozen=True)
class BrightnessContrastPlan:
    """One brightness and one contrast factor per sample, both float32 tensors of shape (B,).

    A factor of 1 leaves the sample unchanged.
    """

    brightness: torch.Tensor
    contrast: torch.Tensor


def sample_brightness_contrast(
    *,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    brightness_range: tuple[float, float] = (-0.2, 0.2),
    contrast_range: tuple[float, float] = (-0.2, 0.2),
    p: float = 0.5,
) -> BrightnessContrastPlan:
    """Draw independent brightness and contrast factors for every sample.

    Args:
        batch_size (int): Number of samples in the batch.
        device (torch.device): Device of the input batch and generator.
        generator (torch.Generator): Random generator used for every draw.
        brightness_range (tuple[float, float]): Range of the brightness adjustment; the factor is `1 + adjustment`.
            Both endpoints must be at least -1 and, with their span, representable in float32. Defaults to (-0.2, 0.2).
        contrast_range (tuple[float, float]): Range of the contrast adjustment; the factor is `1 + adjustment`.
            Both endpoints must be at least -1 and, with their span, representable in float32. Defaults to (-0.2, 0.2).
        p (float): Probability that a sample is adjusted. Defaults to 0.5.

    Returns:
        BrightnessContrastPlan: Factors equal to 1 for samples that are not adjusted.

    Raises:
        ValueError: If the batch size, ranges or probability are invalid.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_brightness_contrast, sample_brightness_contrast
        >>> images = torch.full((2, 3, 4, 4), 100, dtype=torch.uint8)
        >>> plan = sample_brightness_contrast(
        ...     batch_size=2, device=torch.device("cpu"), generator=torch.Generator(), p=1.0
        ... )
        >>> apply_brightness_contrast(images, plan).shape
        torch.Size([2, 3, 4, 4])

    """
    if batch_size < 1:
        raise ValueError("Brightness and contrast require a positive batch size.")
    for name, (low, high) in (("brightness_range", brightness_range), ("contrast_range", contrast_range)):
        if not (-1 <= low <= high <= _FLOAT32_MAX and high - low <= _FLOAT32_MAX):
            raise ValueError(f"Brightness and contrast require -1 <= {name} minimum <= maximum, as float32 values.")
    if not 0 <= p <= 1:
        raise ValueError("Brightness and contrast require 0 <= p <= 1.")
    draws = torch.rand((3, batch_size), generator=generator, device=device, dtype=torch.float32)
    selected = draws[2] < p
    brightness = 1 + brightness_range[0] + (brightness_range[1] - brightness_range[0]) * draws[0]
    contrast = 1 + contrast_range[0] + (contrast_range[1] - contrast_range[0]) * draws[1]
    one = torch.ones((), device=device)
    return BrightnessContrastPlan(torch.where(selected, brightness, one), torch.where(selected, contrast, one))


@torch.no_grad()
def apply_brightness_contrast(values: torch.Tensor, plan: BrightnessContrastPlan) -> torch.Tensor:
    """Adjust contrast around each sample's mean, then brightness, with per-sample factors.

    Each sample computes `clip(brightness * clip(contrast * x + (1 - contrast) * mean))` in float32, where the mean is
    the BT.601 luminance mean for three channels and the channel average otherwise. Values are clipped to [0, 255] for
    uint8 and [0, 1] for float16 and float32. uint8 samples floor the intermediate result and truncate the output,
    matching torchvision's sequential uint8 operations. The input is left untouched.

    Args:
        values (torch.Tensor): uint8, float16 or float32 tensor shaped [B, C, H, W] or [B, H, W].
        plan (BrightnessContrastPlan): One brightness and contrast factor per sample on the input device.

    Returns:
        torch.Tensor: A tensor with the input shape and dtype.

    Raises:
        ValueError: If the dtype or rank is unsupported or the plan does not hold one factor per sample.

    Examples:
        >>> import torch
        >>> from albumentations.batch import BrightnessContrastPlan, apply_brightness_contrast
        >>> images = torch.full((2, 1, 2, 2), 100, dtype=torch.uint8)
        >>> plan = BrightnessContrastPlan(torch.tensor([1.0, 0.5]), torch.tensor([1.0, 1.0]))
        >>> apply_brightness_contrast(images, plan)[:, 0, 0, 0].tolist()
        [100, 50]

    """
    if (
        values.dtype not in _DTYPES
        or values.ndim not in (_MASK_RANK, _IMAGE_RANK)
        or plan.brightness.shape != (len(values),)
        or plan.contrast.shape != (len(values),)
    ):
        raise ValueError(
            "Brightness and contrast need a uint8, float16 or float32 [B, C, H, W] or [B, H, W] batch and one "
            "brightness and contrast factor per sample."
        )
    values = values.detach()
    if values.numel() == 0:
        return values.clone()
    brightness = plan.brightness.to(device=values.device, dtype=torch.float32).contiguous()
    contrast = plan.contrast.to(device=values.device, dtype=torch.float32).contiguous()
    offset = (_sample_means(values) * (1 - contrast)).contiguous()
    if (fused := _blend_with_cuda(values, contrast, offset, brightness)) is not None:
        return fused
    shape = (len(values),) + (1,) * (values.ndim - 1)
    top = 255.0 if values.dtype is torch.uint8 else 1.0
    result = (values.float() * contrast.view(shape) + offset.view(shape)).clamp_(0, top)
    if values.dtype is torch.uint8:
        result.floor_()
    return (result * brightness.view(shape)).clamp_(0, top).to(values.dtype)


def _sample_means(values: torch.Tensor) -> torch.Tensor:
    """Return each sample's mean luminance in the input's value scale as a float32 tensor of shape (B,)."""
    channel_means = _channel_means(values)
    if values.ndim == _IMAGE_RANK and values.size(1) == _RGB_CHANNELS:
        weights = torch.tensor(_GRAY_WEIGHTS, dtype=torch.float32, device=values.device)
        return (channel_means * weights).sum(dim=1)
    return channel_means.mean(dim=1)


def _channel_means(values: torch.Tensor) -> torch.Tensor:
    """Return a float32 (B, C) tensor of channel means, reduced on CUDA without a widened copy of the batch."""
    if _can_use_cuda(values) and (module := _cuda_module(values.device)) is not None:
        try:
            return module.channel_means(values)
        except module.COMPILATION_ERRORS:
            pass
    return values.mean(dim=(-2, -1), dtype=torch.float32).reshape(len(values), -1)


def _can_use_cuda(values: torch.Tensor) -> bool:
    return values.is_cuda and 0 < len(values) <= _MAX_CUDA_BATCH_SIZE and values.is_contiguous() and not is_captured()


@cache
def _cuda_module(device: torch.device) -> ModuleType | None:
    if sys.platform != "linux" or torch.version.cuda is None or torch.cuda.get_device_capability(device) < (8, 0):
        return None
    try:
        from . import _brightness_contrast_cuda
    except ImportError:
        return None
    else:
        return _brightness_contrast_cuda


def _blend_with_cuda(
    values: torch.Tensor,
    contrast: torch.Tensor,
    offset: torch.Tensor,
    brightness: torch.Tensor,
) -> torch.Tensor | None:
    """Adjust every sample in one fused kernel when the layout allows, else return None."""
    if not _can_use_cuda(values) or (module := _cuda_module(values.device)) is None:
        return None
    try:
        return module.brightness_contrast(values, contrast, offset, brightness)
    except module.COMPILATION_ERRORS:
        return None


__all__ = ["BrightnessContrastPlan", "apply_brightness_contrast", "sample_brightness_contrast"]
