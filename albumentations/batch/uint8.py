"""Sample and replay per-image byte transforms on collated PyTorch batches."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from threading import Lock
from typing import Self

import torch
from albucore import apply_uint8_lut
from albucore.tensor_bridge import tensor_to_numpy_storage
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing, get_proxy_mode
from torch.utils._python_dispatch import is_in_torch_dispatch_mode
from torch.utils.dlpack import from_dlpack

from . import _solarize_cuda
from ._capture import is_captured
from ._sampling import _cuda_sampling, _sampling_device

_IMAGE_RANK = 4
_PAIR = 2
_MAX_BITS = 7
_PROBABILITY_TYPES = (int, float)
_SKIP_SOLARIZE = 256
# A single PyTorch AND/XOR costs less than driver dispatch for small batches.
_MIN_MASK_ELEMENTS = 2 * 1024 * 1024
_MAX_UNIT_DRAW = math.nextafter(1.0, 0.0)


@dataclass(frozen=True, slots=True, eq=False)
class SolarizePlan:
    """First code to invert per image, an int16 vector of shape (B,). Code 256 leaves an image unchanged."""

    thresholds: torch.Tensor


@dataclass(frozen=True, slots=True, eq=False)
class PosterizePlan:
    """High-bit AND masks, uint8 of shape (B,) or (B, C). Mask 255 leaves every bit unchanged."""

    masks: torch.Tensor


@dataclass(frozen=True, slots=True, eq=False)
class InvertPlan:
    """One uint8 XOR mask per image, shape (B,). Use 255 to invert all channels or 0 to skip."""

    masks: torch.Tensor


_Draw = tuple[float, int, int]
# Device, shape, constant code or packed bit range, and an optional reserved draw.
_Spec = tuple[torch.device, tuple[int, ...], int, _Draw | None]


@dataclass(frozen=True, slots=True, eq=False)
class _Published:
    tensor: torch.Tensor
    event: torch.cuda.Event


def _tracing_plan() -> bool:
    # Avoid the Python proxy lookup for an ordinary eager call.
    return is_in_torch_dispatch_mode() and get_proxy_mode() is not None


def _materialize(spec: _Spec) -> torch.Tensor:
    if not is_in_torch_dispatch_mode():
        return _plan_tensor(spec)
    # Publish real storage even when the first read happens during fake tracing.
    # Recording the draw itself would discard edits or resample the mask at replay.
    with disable_proxy_modes_tracing(), unset_fake_temporarily():
        return _plan_tensor(spec)


def _plan_tensor(spec: _Spec) -> torch.Tensor:
    device, shape, code, draw = spec
    if draw is None:
        dtype = torch.int16 if code == _SKIP_SOLARIZE else torch.uint8
        return torch.full(shape, code, dtype=dtype, device=device)
    if (masks := _solarize_cuda.replay_masks(shape, device, code, draw)) is not None:
        return masks
    p, seed, offset = draw
    replay = torch.Generator(device=device).manual_seed(seed)
    replay.set_offset(offset)
    result = torch.empty(shape, dtype=torch.uint8, device=device)
    if not code:
        return result.bernoulli_(p, generator=replay).neg_()
    shift, width = code & 7, code >> 3
    if width == 1:
        result.fill_((255 << shift) & 255)
    else:
        result.random_(shift, shift + width, generator=replay)
        result = torch.bitwise_left_shift(255, result)
    _mask_skipped(result, p, 255, replay)
    return result


def _validate_constant(spec: _Spec, values: torch.Tensor) -> None:
    device, shape, _, _ = spec
    if values.dtype is not torch.uint8 or values.ndim != _IMAGE_RANK or values.layout is not torch.strided:
        raise ValueError("Expected a strided uint8 batch of shape [B, C, H, W] on CPU or CUDA.")
    if not values.is_cuda or values.get_device() != device.index or values.size(0) != shape[0]:
        raise ValueError("Expected one parameter per image on the same CUDA device as the batch.")
    if len(shape) == _PAIR and values.size(1) != shape[1]:
        raise ValueError("Posterize requires one mask per image and channel.")


class _DeferredPlan:
    """A CUDA constant or reserved draw, with an editable tensor on first access."""

    field = "masks"
    state: _Spec | _Published | None = None

    @classmethod
    def defer(cls, recipe: _Spec) -> Self:
        plan = cls.__new__(cls)
        object.__setattr__(plan, "state", recipe)
        return plan

    def __getattr__(self, name: str) -> torch.Tensor:
        if name != self.field or self.state is None:
            raise AttributeError(name)
        # Only a first tensor read needs a lock. Concurrent readers share the same one.
        with vars(self).setdefault("lock", Lock()):
            state = self.state
            if not isinstance(state, _Published):
                # The first reader's inference mode must not make the public tensor read-only.
                with torch.inference_mode(False):
                    tensor = _materialize(state)
                event = torch.cuda.Event()
                torch.cuda.current_stream(tensor.device).record_event(event)
                # Replace the recipe atomically. All subsequent applies honor public edits.
                state = _Published(tensor, event)
                object.__setattr__(self, "state", state)
                return tensor
        tensor, event = state.tensor, state.event
        if event.query():
            # Once complete, ordinary dataclass access needs no stream bookkeeping.
            object.__setattr__(self, name, tensor)
        else:
            stream = torch.cuda.current_stream(tensor.device)
            stream.wait_event(event)
            tensor.record_stream(stream)
        return tensor


class _SkippedSolarize(SolarizePlan, _DeferredPlan):
    field = "thresholds"


class _DeferredPosterize(PosterizePlan, _DeferredPlan):
    pass


class _DeferredInvert(InvertPlan, _DeferredPlan):
    pass


def _validate_sampling(
    batch_size: int, device: torch.device | str, generator: torch.Generator, p: float
) -> torch.device:
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not isinstance(p, _PROBABILITY_TYPES) or isinstance(p, bool) or not 0 <= p <= 1:
        raise ValueError("p must be a number in [0, 1].")
    return _sampling_device(device, generator)


def _mask_skipped(parameters: torch.Tensor, p: float, identity: int, generator: torch.Generator) -> None:
    if p < 1:
        draws = torch.rand(parameters.size(0), device=parameters.device, dtype=torch.float32, generator=generator)
        skipped = draws >= p
        parameters.masked_fill_(skipped if parameters.ndim == 1 else skipped.view(-1, 1), identity)


def _threshold_range(bounds: tuple[float, float] | list[float]) -> tuple[float, float]:
    if not isinstance(bounds, (tuple, list)) or len(bounds) != _PAIR:
        raise ValueError("threshold_range must be an ordered pair in [0, 1].")
    low, high = bounds
    if type(low) is not float or type(high) is not float:
        if not all(isinstance(bound, Real) and not isinstance(bound, bool) for bound in (low, high)):
            raise ValueError("threshold_range requires two real numbers.")
        low, high = float(low), float(high)
    if not 0 <= low <= high <= 1:
        raise ValueError("threshold_range must satisfy 0 <= low <= high <= 1.")
    return low, high


def sample_solarize(
    *,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator,
    threshold_range: tuple[float, float] | list[float] = (0.5, 0.5),
    p: float = 0.5,
) -> SolarizePlan:
    """Choose which images to solarize and draw one threshold per selected image to vary how much of the highlights
    become dark.

    Args:
        batch_size (int): Positive number of images.
        device (torch.device | str): CPU or CUDA device shared by the images and generator.
        generator (torch.Generator): Private generator for all random draws.
        threshold_range (tuple[float, float] | list[float]): Ordered uniform bounds in [0, 1]. Defaults to (0.5, 0.5).
        p (float): Probability of selecting each image, in [0, 1]. Defaults to 0.5.

    Returns:
        SolarizePlan: First inverted codes on the requested device. Code 256 skips the image.

    Examples:
        >>> import torch
        >>> from albumentations.batch import sample_solarize
        >>> rng = torch.Generator().manual_seed(137)
        >>> plan = sample_solarize(batch_size=4, device="cpu", generator=rng, threshold_range=(0.2, 0.8))
        >>> plan.thresholds.shape
        torch.Size([4])

    """
    target = _validate_sampling(batch_size, device, generator, p)
    low, high = _threshold_range(threshold_range)
    if p == 0:
        if target.type == "cuda":
            return _SkippedSolarize.defer((target, (batch_size,), _SKIP_SOLARIZE, None))
        return SolarizePlan(torch.full((batch_size,), _SKIP_SOLARIZE, dtype=torch.int16, device=target))
    draw = _draw_cuda_thresholds if target.type == "cuda" and (low != high or p < 1) else _draw_thresholds
    return draw(batch_size, target, generator, low, high, p)


def _draw_thresholds(
    batch_size: int, target: torch.device, generator: torch.Generator, low: float, high: float, p: float
) -> SolarizePlan:
    if target.type == "cuda" and torch.version.cuda is not None and (low != high or p < 1):
        thresholds = _solarize_cuda.sample_thresholds(batch_size, target, generator, low, high, p)
        if thresholds is not None:
            return SolarizePlan(thresholds)
    # Match the CPU comparison before narrowing. Even the next float above 0.2 must leave code 51 intact.
    if low == high:
        thresholds = torch.full((batch_size,), math.ceil(low * 255), dtype=torch.int16, device=target)
    else:
        # uniform_ wraps a rounded upper endpoint to the lower one. Delay the offset when adding it
        # can reach high, or the scale itself when even the width rounds up (subnormal intervals).
        width = high - low
        last = width * _MAX_UNIT_DRAW
        draws = torch.empty(batch_size, dtype=torch.float64, device=target)
        if low + last < high:
            draws.uniform_(low, high, generator=generator)
        elif last < width:
            draws.uniform_(0, width, generator=generator).add_(low)
        else:
            draws.uniform_(generator=generator).mul_(width).add_(low)
        thresholds = draws.mul_(255).ceil_().short()
    _mask_skipped(thresholds, p, _SKIP_SOLARIZE, generator)
    return SolarizePlan(thresholds)


_draw_cuda_thresholds = _cuda_sampling(_draw_thresholds)


def _bit_range(pair: object) -> tuple[int, int]:
    if not isinstance(pair, tuple) or len(pair) != _PAIR:
        raise ValueError("Each num_bits range must be a tuple of two integers.")
    low, high = pair
    if type(low) is not int or type(high) is not int or not 1 <= low <= high <= _MAX_BITS:
        raise ValueError("num_bits requires integers with 1 <= low <= high <= 7.")
    return low, high


def _cuda_posterize_plan(
    shape: tuple[int, ...],
    pairs: tuple[tuple[int, int], ...],
    target: torch.device,
    generator: torch.Generator,
    p: float,
) -> PosterizePlan | None:
    if len(pairs) == 1:
        low, high = pairs[0]
        draws = (low != high) + (p < 1)
        if (draw := _solarize_cuda.reserve_draw(shape[0], target, generator, p, draws)) is not None:
            # Low three bits give the first shift. The next three give the number of possible shifts.
            bit_range = (8 - high) | ((high - low + 1) << 3)
            return _DeferredPosterize.defer((target, shape, bit_range, draw))
        return None
    masks = _solarize_cuda.sample_masks(shape[0], pairs, p, generator)
    return PosterizePlan(masks) if masks is not None else None


def sample_posterize(
    *,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator,
    num_bits: tuple[int, int] | Sequence[tuple[int, int]] = (4, 4),
    channels: int | None = None,
    p: float = 0.5,
) -> PosterizePlan:
    """Choose images for color quantization and sample how many high bits to keep, either across each image or
    independently per channel.

    Args:
        batch_size (int): Positive number of images.
        device (torch.device | str): CPU or CUDA device shared by the images and generator.
        generator (torch.Generator): Private generator for all random draws.
        num_bits (tuple[int, int] | Sequence[tuple[int, int]]): Inclusive integer bounds in [1, 7].
            Pass a tuple for one uniform draw per image or a sequence of tuples for independent draws per channel.
            Defaults to (4, 4).
        channels (int | None): Optional positive channel count to check before sampling. Defaults to None.
        p (float): Probability of selecting each image, shared across its channels. Defaults to 0.5.

    Returns:
        PosterizePlan: High-bit masks on the requested device.

    Examples:
        >>> import torch
        >>> from albumentations.batch import sample_posterize
        >>> plan = sample_posterize(
        ...     batch_size=2, device="cpu", generator=torch.Generator().manual_seed(137),
        ...     num_bits=[(1, 3), (4, 6), (5, 7)], channels=3,
        ... )
        >>> plan.masks.shape
        torch.Size([2, 3])

    """
    target = _validate_sampling(batch_size, device, generator, p)
    if not isinstance(num_bits, (tuple, list, Sequence)) or not num_bits:
        raise ValueError("num_bits must be a pair of integers or one pair per channel.")
    shared = isinstance(num_bits, tuple) and isinstance(num_bits[0], int)
    pairs = (_bit_range(num_bits),) if shared else tuple(map(_bit_range, num_bits))
    if channels is not None and (type(channels) is not int or channels < 1 or (not shared and len(pairs) != channels)):
        raise ValueError("channels must be positive and match the number of per-channel ranges.")
    shape = (batch_size,) if shared else (batch_size, len(pairs))
    # These recipes never touch the generator and need no sampling lock.
    if target.type == "cuda" and torch.version.cuda is not None:
        if not p:
            return _DeferredPosterize.defer((target, shape, 255, None))
        if p == 1 and len(pairs) == 1 and pairs[0][0] == pairs[0][1]:
            mask = (255 << (8 - pairs[0][0])) & 255
            return _DeferredPosterize.defer((target, shape, mask, None))
    draw = _draw_cuda_masks if target.type == "cuda" else _draw_masks
    return draw(shape, pairs, target, generator, float(p))


def _draw_masks(
    shape: tuple[int, ...],
    pairs: tuple[tuple[int, int], ...],
    target: torch.device,
    generator: torch.Generator,
    p: float,
) -> PosterizePlan:
    shared = len(shape) == 1
    if target.type == "cuda" and torch.version.cuda is not None:
        accelerated = _cuda_posterize_plan(shape, pairs, target, generator, p)
        if accelerated is not None:
            return accelerated
    if p == 0:
        return PosterizePlan(torch.full(shape, 255, dtype=torch.uint8, device=target))
    if shared and pairs[0][0] == pairs[0][1]:
        mask = (255 << (8 - pairs[0][0])) & 255
        masks = torch.full(shape, mask, dtype=torch.uint8, device=target)
        _mask_skipped(masks, p, 255, generator)
        return PosterizePlan(masks)
    # Draw the number of discarded bits directly, then shift all masks in one pass.
    shifts = torch.empty(shape, dtype=torch.uint8, device=target)
    columns = (shifts,) if shared else shifts.unbind(1)
    for column, (low, high) in zip(columns, pairs, strict=True):
        if low == high:
            column.fill_(8 - low)
        else:
            column.random_(8 - high, 9 - low, generator=generator)
    masks = torch.bitwise_left_shift(255, shifts)
    _mask_skipped(masks, p, 255, generator)
    return PosterizePlan(masks)


_draw_cuda_masks = _cuda_sampling(_draw_masks)


def sample_invert(
    *,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator,
    p: float = 0.5,
) -> InvertPlan:
    """Select each image independently for midpoint inversion to vary contrast polarity while keeping all channels
    of an image together.

    Args:
        batch_size (int): Positive number of images.
        device (torch.device | str): CPU or CUDA device shared by the images and generator.
        generator (torch.Generator): Private generator for all random draws.
        p (float): Probability of inverting each image, in [0, 1]. Defaults to 0.5.

    Returns:
        InvertPlan: A mask of 255 for selected images and 0 for skipped images.

    Examples:
        >>> import torch
        >>> from albumentations.batch import sample_invert
        >>> plan = sample_invert(batch_size=2, device="cpu", generator=torch.Generator(), p=1)
        >>> plan.masks.tolist()
        [255, 255]

    """
    target = _validate_sampling(batch_size, device, generator, p)
    if p in {0, 1}:
        if target.type == "cuda":
            return _DeferredInvert.defer((target, (batch_size,), 255 if p else 0, None))
        return InvertPlan(torch.full((batch_size,), 255 if p else 0, dtype=torch.uint8, device=target))
    draw = _draw_cuda_invert if target.type == "cuda" else _draw_invert
    return draw(batch_size, target, generator, p)


def _draw_invert(batch_size: int, target: torch.device, generator: torch.Generator, p: float) -> InvertPlan:
    if target.type == "cuda" and torch.version.cuda is not None:
        draw = _solarize_cuda.reserve_draw(batch_size, target, generator, p)
        if draw is not None:
            return _DeferredInvert.defer((target, (batch_size,), 0, draw))
    masks = torch.empty(batch_size, dtype=torch.uint8, device=target)
    return InvertPlan(masks.bernoulli_(p, generator=generator).neg_())


_draw_cuda_invert = _cuda_sampling(_draw_invert)


def _validate_batch(values: torch.Tensor, parameters: torch.Tensor, dtype: torch.dtype) -> None:
    if (
        values.ndim != _IMAGE_RANK
        or values.dtype is not torch.uint8
        or not (values.is_cuda or values.is_cpu)
        or values.layout is not torch.strided
    ):
        raise ValueError("Expected a strided uint8 batch of shape [B, C, H, W] on CPU or CUDA.")
    same_device = (
        parameters.is_cuda and parameters.get_device() == values.get_device() if values.is_cuda else parameters.is_cpu
    )
    if parameters.dtype is not dtype or not same_device or parameters.layout is not torch.strided:
        raise ValueError(f"Expected a strided {dtype} plan on the same device as the batch.")


def apply_solarize(values: torch.Tensor, plan: SolarizePlan) -> torch.Tensor:
    """Invert highlights at or above a per-image threshold to create a photographic negative in bright areas and
    preserve darker tones.

    Args:
        values (torch.Tensor): CPU or CUDA uint8 images shaped [B, C, H, W].
        plan (SolarizePlan): One int16 code per image on the input device. The first inverted code is
            ceil(255 * threshold). Code 256 skips the image.

    Returns:
        torch.Tensor: A new tensor with the input shape, dtype and device.

    Examples:
        >>> import torch
        >>> from albumentations.batch import SolarizePlan, apply_solarize
        >>> images = torch.tensor([[[[50, 51]]]], dtype=torch.uint8)
        >>> apply_solarize(images, SolarizePlan(torch.tensor([51], dtype=torch.int16))).tolist()
        [[[[50, 204]]]]

    """
    if not isinstance(plan, SolarizePlan):
        raise TypeError("Solarize requires a SolarizePlan.")
    if type(plan) is _SkippedSolarize and type(spec := plan.state) is tuple and not _tracing_plan():
        _validate_constant(spec, values)
        return values.clone()
    thresholds = plan.thresholds
    _validate_batch(values, thresholds, torch.int16)
    if thresholds.ndim != 1 or thresholds.size(0) != values.size(0):
        raise ValueError("Solarize requires one threshold per image.")
    if values.numel() == 0:
        return values.clone()
    if is_captured():
        # DLPack storage escapes the graph. vmap also requires an out-of-place comparison.
        return torch.where(values >= thresholds.view(-1, 1, 1, 1), ~values, values)
    if values.is_cpu:
        codes = torch.arange(256, dtype=torch.uint8, device=values.device)
        tables = torch.where(codes >= thresholds[:, None], ~codes, codes)
        # Only the temporary DLPack storage wrapper loses resizability when Albucore exports to NumPy.
        pixels = from_dlpack(values.resolve_neg().__dlpack__())
        return apply_uint8_lut(pixels, tensor_to_numpy_storage(tables))
    if torch.version.cuda is not None and (result := _solarize_cuda.solarize(values, thresholds)) is not None:
        return result
    # Reuse the output as a 0/255 mask instead of allocating an inverted batch and a boolean condition.
    output = torch.empty_like(values)
    torch.ge(values, thresholds.view(-1, 1, 1, 1), out=output)
    return output.neg_().bitwise_xor_(values)


def apply_posterize(values: torch.Tensor, plan: PosterizePlan) -> torch.Tensor:
    """Discard the low bits of selected images to simulate reduced color depth. Reuse a plan to keep the same
    quantization across views.

    Args:
        values (torch.Tensor): CPU or CUDA uint8 images shaped [B, C, H, W].
        plan (PosterizePlan): A uint8 mask per image or per image and channel, on the input device.

    Returns:
        torch.Tensor: A new tensor with the input shape, dtype and device.

    Examples:
        >>> import torch
        >>> from albumentations.batch import PosterizePlan, apply_posterize
        >>> images = torch.tensor([[[[255, 19]]]], dtype=torch.uint8)
        >>> apply_posterize(images, PosterizePlan(torch.tensor([240], dtype=torch.uint8))).tolist()
        [[[[240, 16]]]]

    """
    if not isinstance(plan, PosterizePlan):
        raise TypeError("Posterize requires a PosterizePlan.")
    if type(plan) is _DeferredPosterize and type(spec := plan.state) is tuple and not _tracing_plan():
        device, shape, code, draw = spec
        if draw is None:
            _validate_constant(spec, values)
            return values.clone() if code == 255 else values & code
        if len(shape) == _PAIR and (values.ndim != _IMAGE_RANK or values.size(1) != shape[1]):
            raise ValueError("Posterize requires one mask per image and channel.")
        result = _solarize_cuda.mask_draw(values, device, shape[0], draw, code)
        if result is not None:
            return result
    masks = plan.masks
    _validate_batch(values, masks, torch.uint8)
    batch_size = values.size(0)
    if masks.ndim == 1 and masks.size(0) == batch_size:
        channels = 1
    elif masks.ndim == _PAIR and masks.size(0) == batch_size and masks.size(1) == values.size(1):
        channels = values.size(1)
    else:
        raise ValueError("Posterize requires one mask per image or one per image and channel.")
    if (
        values.is_cuda
        and values.numel() >= _MIN_MASK_ELEMENTS
        and torch.version.cuda is not None
        and (result := _solarize_cuda.posterize(values, masks)) is not None
    ):
        return result
    return values & masks.view(batch_size, channels, 1, 1)


def apply_invert(values: torch.Tensor, plan: InvertPlan) -> torch.Tensor:
    """Replace every code x with 255 - x in selected images, matching InvertImg with the midpoint method.
    Applying the same plan twice restores the batch.

    Args:
        values (torch.Tensor): CPU or CUDA uint8 images shaped [B, C, H, W].
        plan (InvertPlan): A uint8 mask per image on the input device.

    Returns:
        torch.Tensor: A new tensor with the input shape, dtype and device.

    Examples:
        >>> import torch
        >>> from albumentations.batch import InvertPlan, apply_invert
        >>> images = torch.tensor([[[[0, 100, 255]]]], dtype=torch.uint8)
        >>> apply_invert(images, InvertPlan(torch.tensor([255], dtype=torch.uint8))).tolist()
        [[[[255, 155, 0]]]]

    """
    if not isinstance(plan, InvertPlan):
        raise TypeError("Invert requires an InvertPlan.")
    if type(plan) is _DeferredInvert and type(spec := plan.state) is tuple and not _tracing_plan():
        device, shape, code, draw = spec
        if draw is None:
            _validate_constant(spec, values)
            return ~values if code else values.clone()
        result = _solarize_cuda.mask_draw(values, device, shape[0], draw)
        if result is not None:
            return result
    masks = plan.masks
    _validate_batch(values, masks, torch.uint8)
    batch_size = values.size(0)
    if masks.ndim != 1 or masks.size(0) != batch_size:
        raise ValueError("Invert requires one mask per image.")
    if (
        values.is_cuda
        and values.numel() >= _MIN_MASK_ELEMENTS
        and torch.version.cuda is not None
        and (result := _solarize_cuda.invert(values, masks)) is not None
    ):
        return result
    return values ^ masks.view(batch_size, 1, 1, 1)


__all__ = [
    "InvertPlan",
    "PosterizePlan",
    "SolarizePlan",
    "apply_invert",
    "apply_posterize",
    "apply_solarize",
    "sample_invert",
    "sample_posterize",
    "sample_solarize",
]
