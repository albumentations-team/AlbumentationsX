"""Sample and apply per-sample brightness and contrast factors for collated images and volumes."""

from __future__ import annotations

import sys
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from itertools import count, product
from numbers import Real
from typing import TYPE_CHECKING
from warnings import warn

import torch
from torch import _foreach_add_, _foreach_mul
from torch.autograd.forward_ad import unpack_dual

from ._capture import is_captured, is_transformed
from ._sampling import _cuda_sampling

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

_DTYPES = frozenset({torch.uint8, torch.float16, torch.float32})
_VOLUME_RANK = 5
_IMAGE_RANK = 4
_MASK_RANK = 3
_RGB_CHANNELS = 3
_GRAY_WEIGHTS = (0.299, 0.587, 0.114)
_MAX_CUDA_BATCH_SIZE = 2**16 - 1
_FLOAT32_MAX = torch.finfo(torch.float32).max
_VOLUME_SETUP_FAILURES = count()
_CAPTURED_VOLUME_BYTES = 64 * 1024**2


@dataclass(frozen=True)
class BrightnessContrastPlan:
    """One brightness and one contrast factor per sample, both float32 tensors of shape (B,).

    A pair of ones leaves the sample unchanged. Each volume shares its pair across depth. Replaying a plan on a
    different input recomputes the slice means.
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


def apply_brightness_contrast(values: torch.Tensor, plan: BrightnessContrastPlan) -> torch.Tensor:
    """Adjust contrast around each image or depth slice's mean, then scale brightness. A shared pair of factors
    changes exposure consistently across a volume while preserving differences in slice illumination.

    Each sample computes `clip(brightness * clip(contrast * x + (1 - contrast) * mean))` in float32, where the mean is
    the BT.601 luminance mean for three channels and the channel average otherwise. Values are clipped to [0, 255] for
    uint8 and [0, 1] for float16 and float32. uint8 samples floor the intermediate result and truncate the output,
    matching torchvision's sequential uint8 operations. The input is left untouched.

    Volume calculations use float32 and round once to the output dtype. For the default adjustment ranges, compare
    with the CPU float32 transform using absolute tolerance 1e-5 for float32 or 2**-10 after rounding to float16.
    If Triton setup fails for a CUDA volume, PyTorch handles the operation. The first failure emits a RuntimeWarning.
    Later calls can retry Triton.

    Args:
        values (torch.Tensor): uint8, float16 or float32 tensor shaped [B, C, H, W] or [B, H, W], or a strided float16
            or float32 volume batch shaped [B, C, D, H, W] on CPU or CUDA. Floating values must be in [0, 1].
        plan (BrightnessContrastPlan): One pair of factors per sample. For images, the factors are converted to
            float32 on the input device. Volumes require strided float32 vectors already on the same device
            to avoid implicit transfers. Convert uint8 volumes to floating point in [0, 1] before applying a plan.

    Returns:
        torch.Tensor: An independent, non-inference tensor with the input shape and dtype, outside autograd.

    Raises:
        ValueError: If the input rank or dtype is unsupported, the plan has the wrong shape, or the volume
            and plan fail the dtype, layout or device requirements.

    Examples:
        >>> import torch
        >>> from albumentations.batch import BrightnessContrastPlan, apply_brightness_contrast
        >>> images = torch.full((2, 1, 2, 2), 100, dtype=torch.uint8)
        >>> plan = BrightnessContrastPlan(torch.tensor([1.0, 0.5]), torch.tensor([1.0, 1.0]))
        >>> apply_brightness_contrast(images, plan)[:, 0, 0, 0].tolist()
        [100, 50]
        >>> from albumentations.batch import sample_brightness_contrast
        >>> volumes = torch.tensor([0.2, 0.8]).view(1, 1, 2, 1, 1).expand(2, 1, 2, 4, 4)
        >>> fixed = sample_brightness_contrast(
        ...     batch_size=2, device=volumes.device, generator=torch.Generator().manual_seed(137),
        ...     brightness_range=(0.0, 0.0), contrast_range=(-1.0, -1.0), p=1.0,
        ... )
        >>> torch.allclose(apply_brightness_contrast(volumes, fixed), volumes)
        True
        >>> flipped = volumes.flip(2)
        >>> torch.allclose(apply_brightness_contrast(flipped, fixed), flipped)
        True

    """
    # Dynamo cannot trace the inference-mode query, so compiled calls always leave the mode.
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        # A later model backward may need to save the output.
        with torch.inference_mode(False):
            return _apply(values, plan)
    return _apply(values, plan)


@torch.no_grad()
def _apply(values: torch.Tensor, plan: BrightnessContrastPlan) -> torch.Tensor:
    if values.ndim == _VOLUME_RANK:
        _validate_volume(values, plan)
        values = _primal(values)
        if not values.numel():
            return values.clone()
        return _apply_volume(values, _primal(plan.brightness), _primal(plan.contrast))
    if (
        values.dtype not in _DTYPES
        or values.ndim not in (_MASK_RANK, _IMAGE_RANK)
        or plan.brightness.shape != (values.shape[0],)
        or plan.contrast.shape != (values.shape[0],)
    ):
        raise ValueError(
            "Brightness and contrast need a uint8, float16 or float32 [B, C, H, W] or [B, H, W] batch and one "
            "brightness and contrast factor per sample."
        )
    values = _primal(values)
    if values.numel() == 0:
        return values.clone()
    brightness = _primal(plan.brightness).to(device=values.device, dtype=torch.float32).resolve_neg().contiguous()
    contrast = _primal(plan.contrast).to(device=values.device, dtype=torch.float32).resolve_neg().contiguous()
    # CPU reductions widen the input. Keep that owned copy for the two pointwise steps.
    source = values.float() if values.device.type == "cpu" else values
    offset = (_sample_means(source) * (1 - contrast)).contiguous()
    if (fused := _blend_with_cuda(values, contrast, offset, brightness)) is not None:
        return fused
    shape = (values.shape[0],) + (1,) * (values.ndim - 1)
    top = 255.0 if values.dtype is torch.uint8 else 1.0
    gain = contrast.view(shape)
    if is_transformed():
        # vmap cannot write batched factors into an unbatched copy of the input.
        result = (source.float() * gain + offset.view(shape)).clamp(0, top)
        if values.dtype is torch.uint8:
            result = result.floor()
        return (result * brightness.view(shape)).clamp(0, top).to(values.dtype)
    result = values * gain if values.dtype is torch.float32 else source.float().mul_(gain)
    result.add_(offset.view(shape)).clamp_(0, top)
    if values.dtype is torch.uint8:
        result.floor_()
    return result.mul_(brightness.view(shape)).clamp_(0, top).to(values.dtype)


def _primal(tensor: torch.Tensor) -> torch.Tensor:
    # no_grad alone leaves forward-mode tangents attached.
    return tensor.detach() if tensor.requires_grad else unpack_dual(tensor).primal


def _validate_volume(values: torch.Tensor, plan: BrightnessContrastPlan) -> None:
    if (
        values.dtype not in (torch.float16, torch.float32)
        or values.device.type not in ("cpu", "cuda")
        or values.layout != torch.strided
        or any(
            not isinstance(field, torch.Tensor)
            or field.device != values.device
            or field.layout != torch.strided
            or field.dtype != torch.float32
            or field.shape != (values.shape[0],)
            for field in (plan.brightness, plan.contrast)
        )
    ):
        raise ValueError(
            "Brightness and contrast need a strided float16 or float32 [B, C, D, H, W] batch and two float32 "
            "vectors of length B on the same CPU or CUDA device."
        )


@cache
def _load_volume_cuda(device: torch.device) -> ModuleType | None:
    if sys.platform != "linux" or torch.version.cuda is None or torch.cuda.get_device_capability(device) < (8, 0):
        return None
    return import_module("._brightness_contrast_cuda", __package__)


def _warn_volume_fallback(stage: str) -> None:
    # Share one warning across import and compilation failures without caching a failed attempt.
    if next(_VOLUME_SETUP_FAILURES) == 0:
        warn(
            f"Triton {stage} failed for apply_brightness_contrast on CUDA volumes. "
            "Falling back to PyTorch, which may be slower.",
            RuntimeWarning,
            stacklevel=2,
        )


def _volume_cuda_module(device: torch.device) -> ModuleType | None:
    # The optional backend can fail anywhere during import. Cache successful imports only.
    with suppress(Exception):
        return _load_volume_cuda(device)
    _warn_volume_fallback("import")
    return None


def _can_launch_volume(values: torch.Tensor, brightness: torch.Tensor, contrast: torch.Tensor) -> bool:
    """Raw pointers cannot honor tensor overrides, lazy signs or intercepted operations."""
    tensors = (values, brightness, contrast)
    return (
        not is_captured()
        and all(type(tensor) is torch.Tensor and not tensor.is_neg() for tensor in tensors)
        and not torch.overrides.has_torch_function(tensors)
    )


def _apply_volume(values: torch.Tensor, brightness: torch.Tensor, contrast: torch.Tensor) -> torch.Tensor:
    # vmap rejects writes into unbatched scratch, and Dynamo cannot trace the lazy-sign query.
    if is_transformed() or torch.compiler.is_compiling():
        return _apply_volume_out_of_place(values, brightness, contrast)
    if (
        values.dtype == torch.float16
        and values.is_cuda
        and values.is_contiguous()
        and brightness.is_contiguous()
        and contrast.is_contiguous()
        and _can_launch_volume(values, brightness, contrast)
        and (module := _volume_cuda_module(values.device)) is not None
        and (result := module.apply_volume(values, brightness, contrast)) is not None
    ):
        return result
    return _apply_volume_portable(values, brightness, contrast)


def _volume_tiles(shape: torch.Size, capacity: int) -> Iterator[tuple[slice, ...]]:
    """Fit whole planes first, splitting the spatial axes only for oversized planes."""
    steps = [1] * len(shape)
    for axis in (4, 3, 1, 2, 0):
        steps[axis] = min(shape[axis], capacity)
        capacity //= steps[axis]
    starts = [range(0, size, step) for size, step in zip(shape, steps, strict=True)]
    for origin in product(*starts):
        yield tuple(slice(start, start + step) for start, step in zip(origin, steps, strict=True))


def _copy_volume_tile(scratch: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    # CPU half-to-float copy_ can read the physical sign of a negative view.
    return scratch[: source.numel()].view_as(source).copy_(source.resolve_neg())


def _volume_means(values: torch.Tensor, scratch: torch.Tensor | None = None) -> torch.Tensor:
    """Compute float32 luminance per (volume, slice) without merging depth into channels."""
    if values.dtype == torch.float32:
        planes = values.mean(dim=(-2, -1))
    else:
        # A CPU mean(dtype=float32) can implicitly widen the entire half batch.
        if scratch is None:
            scratch = _volume_scratch(values)
        pixels = values.size(-2) * values.size(-1)
        # Small late tiles can disappear in a long FP32 sum. Only widen the B*C*D totals
        # when a spatial plane spans multiple tiles. The tile and final means stay FP32.
        accumulator = torch.float64 if pixels > scratch.numel() else torch.float32
        planes = torch.zeros(values.shape[:3], dtype=accumulator, device=values.device)
        for index in _volume_tiles(values.shape, scratch.numel()):
            source = values[index]
            tile = _copy_volume_tile(scratch, source)
            planes[index[:3]].add_(tile.sum(dim=(-2, -1)))
        planes = planes.div_(pixels).float()
    return _slice_luminance(planes)


def _slice_luminance(planes: torch.Tensor) -> torch.Tensor:
    """Reduce float32 (B, C, D) plane means to one luminance per (volume, slice)."""
    if planes.size(1) != _RGB_CHANNELS:
        return planes.mean(dim=1)
    red, green, blue = planes.unbind(dim=1)
    return red.mul(_GRAY_WEIGHTS[0]).add_(green, alpha=_GRAY_WEIGHTS[1]).add_(blue, alpha=_GRAY_WEIGHTS[2])


def _volume_scratch(values: torch.Tensor) -> torch.Tensor:
    # At most 4 MiB, or half the volume batch in float32, rounded up.
    capacity = min(1 << 20, (values.numel() + 1) // 2)
    if values.is_neg():
        # Leave room within the same byte budget to materialize one signed half tile.
        capacity = max(1, capacity // 2)
    return torch.empty(capacity, device=values.device, dtype=torch.float32)


def _apply_volume_portable(values: torch.Tensor, brightness: torch.Tensor, contrast: torch.Tensor) -> torch.Tensor:
    """Reuse owned float32 storage for both clamps and round only on output."""
    scratch = _volume_scratch(values) if values.dtype == torch.float16 else None
    # Resolve a lazy sign in the owned destination instead of letting individual operations copy the batch.
    owns_values = scratch is None and values.is_neg()
    if owns_values:
        values = values.clone()
    offset = _volume_means(values, scratch).mul_(1 - contrast[:, None])[:, None, :, None, None]
    contrast = contrast[:, None, None, None, None]
    brightness = brightness[:, None, None, None, None]
    if scratch is None:
        result = values.mul_(contrast) if owns_values else values * contrast
        return result.add_(offset).clamp_(0, 1).mul_(brightness).clamp_(0, 1)

    result = torch.empty_like(values)
    for index in _volume_tiles(values.shape, scratch.numel()):
        rows, _, depth, _, _ = index
        source = values[index]
        tile = _copy_volume_tile(scratch, source)
        tile.mul_(contrast[rows]).add_(offset[rows, :, depth]).clamp_(0, 1)
        result[index].copy_(tile.mul_(brightness[rows]).clamp_(0, 1))
    return result


def _apply_volume_out_of_place(values: torch.Tensor, brightness: torch.Tensor, contrast: torch.Tensor) -> torch.Tensor:
    # A Python loop over the batch would pin its size in an exported program.
    if torch.compiler.is_exporting():
        return _blend_volume(values, brightness, contrast)
    # Every depth slice is adjusted on its own, so blocks of volumes, or of slices in a large volume, bound FP32 copies.
    _, channels, depth, height, width = values.shape
    slices = max(1, _CAPTURED_VOLUME_BYTES // (2 * channels * height * width * torch.float32.itemsize))
    volumes = max(1, slices // depth)
    blocks = [
        torch.cat(
            [
                _blend_volume(
                    values[start : start + volumes, :, first : first + slices],
                    brightness[start : start + volumes],
                    contrast[start : start + volumes],
                )
                for first in range(0, depth, slices)
            ],
            dim=2,
        )
        for start in range(0, values.shape[0], volumes)
    ]
    return torch.cat(blocks) if len(blocks) > 1 else blocks[0]


def _blend_volume(values: torch.Tensor, brightness: torch.Tensor, contrast: torch.Tensor) -> torch.Tensor:
    wide = values.float()
    offset = _slice_luminance(wide.mean(dim=(-2, -1))) * (1 - contrast[:, None])
    result = (wide * contrast[:, None, None, None, None] + offset[:, None, :, None, None]).clamp(0, 1)
    return (result * brightness[:, None, None, None, None]).clamp(0, 1).to(values.dtype)


def _sample_means(values: torch.Tensor) -> torch.Tensor:
    """Return each sample's mean luminance in the input's value scale as a float32 tensor of shape (B,)."""
    channel_means = _channel_means(values)
    if values.ndim == _IMAGE_RANK and values.size(1) == _RGB_CHANNELS:
        if values.is_cuda:
            # A host tensor literal would synchronize the current CUDA stream.
            weights = channel_means.new_empty(_RGB_CHANNELS)
            for index, weight in enumerate(_GRAY_WEIGHTS):
                weights[index].fill_(weight)
        else:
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
    return values.mean(dim=(-2, -1), dtype=torch.float32).reshape(values.shape[0], -1)


def _can_use_cuda(values: torch.Tensor) -> bool:
    return (
        values.is_cuda
        and 0 < values.shape[0] <= _MAX_CUDA_BATCH_SIZE
        and values.is_contiguous()
        and not is_captured()
        and not values.is_neg()
    )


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
