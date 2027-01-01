"""Sample and apply per-sample brightness and contrast factors for a collated image batch."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import cache
from numbers import Real
from typing import TYPE_CHECKING

import torch
from torch import _foreach_add_, _foreach_mul

from ._sampling import _cuda_sampling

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


def _sampling_device(device: torch.device | str, generator: torch.Generator) -> torch.device:
    if not isinstance(generator, torch.Generator):
        raise TypeError("Brightness and contrast require an explicit torch.Generator.")
    source = generator.device
    source_index = torch.cuda.current_device() if source.type == "cuda" and source.index is None else source.index
    message = "Brightness and contrast require a generator on the batch's CPU or CUDA device."
    if isinstance(device, str):
        # Check the text first. torch.device can narrow cuda:256 to cuda:0.
        if device.startswith("cuda:") and device != f"cuda:{source_index}":
            raise ValueError(message)
        try:
            device = torch.device(device)
        except RuntimeError as error:
            raise ValueError(message) from error
    if not isinstance(device, torch.device) or device.type != source.type or device.type not in ("cpu", "cuda"):
        raise ValueError(message)
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        if source_index != index:
            raise ValueError(message)
    if generator is torch.default_generator or (
        device.type == "cuda"
        and source_index is not None
        and source_index < len(torch.cuda.default_generators)
        and generator is torch.cuda.default_generators[source_index]
    ):
        raise ValueError("Brightness and contrast require a private generator. Default generators are global.")
    return device


def _adjustment_range(bounds: tuple[float, float], name: str) -> tuple[float, float]:
    message = f"Brightness and contrast require -1 <= {name} minimum <= maximum, as float32 values."
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(message)
    low, high = bounds
    if (
        not isinstance(low, (float, int, Real))
        or not isinstance(high, (float, int, Real))
        or not -1 <= low <= high <= _FLOAT32_MAX
    ):
        raise ValueError(message)
    low, high = float(low), float(high)
    if high - low > _FLOAT32_MAX:
        raise ValueError(message)
    return low, high


def sample_brightness_contrast(
    *,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    brightness_range: tuple[float, float] = (-0.2, 0.2),
    contrast_range: tuple[float, float] = (-0.2, 0.2),
    p: float = 0.5,
) -> BrightnessContrastPlan:
    """Draw independent brightness and contrast factors for each image or volume. One decision selects both adjustments
    for all slices of a volume.

    Args:
        batch_size (int): Number of samples in the batch.
        device (torch.device): Device of the input batch and generator.
        generator (torch.Generator): Private generator used for every draw, including at p=0.
            Sampling advances only this handle. CUDA state shared with other handles is separated on success.
        brightness_range (tuple[float, float]): Range of the brightness adjustment; the factor is `1 + adjustment`.
            Both endpoints must be at least -1 and, with their span, representable in float32. Defaults to (-0.2, 0.2).
        contrast_range (tuple[float, float]): Range of the contrast adjustment; the factor is `1 + adjustment`.
            Both endpoints must be at least -1 and, with their span, representable in float32. Defaults to (-0.2, 0.2).
        p (float): Probability that a sample is adjusted. Defaults to 0.5.

    Returns:
        BrightnessContrastPlan: Factors equal to 1 for samples that are not adjusted.

    Raises:
        TypeError: If the generator is missing or invalid.
        ValueError: If the batch size, ranges, probability or generator device are invalid, or the generator is global.
        RuntimeError: If a callback reenters CUDA batch sampling on the same thread, even with another generator.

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
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("Brightness and contrast require a positive batch size.")
    device = _sampling_device(device, generator)
    low_b, high_b = _adjustment_range(brightness_range, "brightness_range")
    low_c, high_c = _adjustment_range(contrast_range, "contrast_range")
    if not isinstance(p, (float, int, Real)) or not 0 <= p <= 1:
        raise ValueError("Brightness and contrast require 0 <= p <= 1.")
    probability = float(p)
    if device.type == "cpu":
        return _draw_plan(batch_size, device, generator, probability, low_b, high_b, low_c, high_c)
    return _draw_cuda_plan(batch_size, device, generator, probability, low_b, high_b, low_c, high_c)


@_cuda_sampling
def _draw_cuda_plan(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    probability: float,
    low_b: float,
    high_b: float,
    low_c: float,
    high_c: float,
) -> BrightnessContrastPlan:
    # Distinct CUDA handles can share the global state. Publish only a completed draw.
    private = generator.clone_state()
    draws = torch.rand((3, batch_size), generator=private, device=device, dtype=torch.float32)
    first, second, selection = draws.unbind()
    # Apply each operation to both rows in one launch. Keep FP32 rounding between the two operations.
    brightness, contrast = _foreach_mul((first, second), [high_b - low_b, high_c - low_c])
    _foreach_add_((brightness, contrast), [1 + low_b, 1 + low_c])
    if probability < 1:
        skipped = selection >= probability
        brightness.masked_fill_(skipped, 1)
        contrast.masked_fill_(skipped, 1)
    plan = BrightnessContrastPlan(brightness, contrast)
    generator.graphsafe_set_state(private)
    return plan


def _draw_plan(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
    probability: float,
    low_b: float,
    high_b: float,
    low_c: float,
    high_c: float,
) -> BrightnessContrastPlan:
    draws = torch.rand((3, batch_size), generator=generator, device=device, dtype=torch.float32)
    skipped = draws[2] >= probability
    brightness = (draws[0] * (high_b - low_b)).add_(1 + low_b).masked_fill_(skipped, 1)
    contrast = (draws[1] * (high_c - low_c)).add_(1 + low_c).masked_fill_(skipped, 1)
    return BrightnessContrastPlan(brightness, contrast)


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
    return values.is_cuda and 0 < len(values) <= _MAX_CUDA_BATCH_SIZE and values.is_contiguous()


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
