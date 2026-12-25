"""Sample and replay per-image byte transforms on collated PyTorch batches."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import torch
from albucore import apply_uint8_lut
from albucore.tensor_bridge import tensor_to_numpy_storage
from torch.utils.dlpack import from_dlpack

_IMAGE_RANK = 4
_PAIR = 2
_MAX_BITS = 7
_SKIP_SOLARIZE = 256
_MAX_UNIT_DRAW = math.nextafter(1.0, 0.0)
# For smaller batches, launching three ATen operations costs less than dispatch through the CUDA driver.
_MIN_CUDA_ELEMENTS = 6 * 1024 * 1024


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


def _validate_sampling(
    batch_size: int, device: torch.device | str, generator: torch.Generator, p: float
) -> torch.device:
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not isinstance(p, (int, float)) or isinstance(p, bool) or not 0 <= p <= 1:
        raise ValueError("p must be a number in [0, 1].")
    if not isinstance(generator, torch.Generator):
        raise TypeError("Sampling requires an explicit torch.Generator.")
    if not isinstance(device, (str, torch.device)):
        raise TypeError("device must be a CPU or CUDA device.")
    target = generator.device
    if target.type == "cpu" and str(device) in {"cpu", "cpu:0"}:
        return target
    if target.type == "cuda":
        # Compare strings before torch.device can narrow e.g. cuda:256 to cuda:0.
        if device == target or device == str(target):
            return target
        if str(device) == "cuda" and torch.cuda.current_device() == target.index:
            return target
    raise ValueError("The generator must be on the requested CPU or CUDA device.")


def _mask_skipped(parameters: torch.Tensor, p: float, identity: int, generator: torch.Generator) -> None:
    if p < 1:
        draws = torch.rand(len(parameters), device=parameters.device, dtype=torch.float32, generator=generator)
        skipped = draws >= p
        parameters.masked_fill_(skipped if parameters.ndim == 1 else skipped[:, None], identity)


def sample_solarize(
    *,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator,
    threshold_range: tuple[float, float] = (0.5, 0.5),
    p: float = 0.5,
) -> SolarizePlan:
    """Choose which images to solarize and draw one threshold per selected image to vary how much of the highlights
    become dark.

    Args:
        batch_size (int): Positive number of images.
        device (torch.device | str): CPU or CUDA device shared by the images and generator.
        generator (torch.Generator): Source of all random draws.
        threshold_range (tuple[float, float]): Ordered uniform bounds in [0, 1]. Defaults to (0.5, 0.5).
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
    if not isinstance(threshold_range, tuple) or len(threshold_range) != _PAIR:
        raise ValueError("threshold_range must be an ordered pair in [0, 1].")
    low, high = threshold_range
    if not all(isinstance(bound, Real) and not isinstance(bound, bool) for bound in (low, high)):
        raise ValueError("threshold_range requires two real numbers.")
    low, high = float(low), float(high)
    if not 0 <= low <= high <= 1:
        raise ValueError("threshold_range must satisfy 0 <= low <= high <= 1.")
    if p == 0:
        return SolarizePlan(torch.full((batch_size,), _SKIP_SOLARIZE, dtype=torch.int16, device=target))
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


def _bit_range(pair: object) -> tuple[int, int]:
    if not isinstance(pair, tuple) or len(pair) != _PAIR:
        raise ValueError("Each num_bits range must be a tuple of two integers.")
    low, high = pair
    if type(low) is not int or type(high) is not int or not 1 <= low <= high <= _MAX_BITS:
        raise ValueError("num_bits requires integers with 1 <= low <= high <= 7.")
    return low, high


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
        generator (torch.Generator): Source of all random draws.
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
    if not isinstance(num_bits, Sequence) or not num_bits:
        raise ValueError("num_bits must be a pair of integers or one pair per channel.")
    shared = isinstance(num_bits, tuple) and isinstance(num_bits[0], int)
    pairs = (_bit_range(num_bits),) if shared else tuple(_bit_range(pair) for pair in num_bits)
    if channels is not None and (type(channels) is not int or channels < 1 or (not shared and len(pairs) != channels)):
        raise ValueError("channels must be positive and match the number of per-channel ranges.")
    shape = (batch_size,) if shared else (batch_size, len(pairs))
    if p == 0:
        return PosterizePlan(torch.full(shape, 255, dtype=torch.uint8, device=target))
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
        generator (torch.Generator): Source of all random draws.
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
    masks = torch.empty(batch_size, dtype=torch.uint8, device=target)
    if p in {0, 1}:
        return InvertPlan(masks.fill_(255 if p else 0))
    return InvertPlan(masks.bernoulli_(p, generator=generator).neg_())


def _validate_batch(values: torch.Tensor, parameters: torch.Tensor, dtype: torch.dtype) -> None:
    if (
        values.ndim != _IMAGE_RANK
        or values.dtype != torch.uint8
        or values.device.type not in {"cpu", "cuda"}
        or values.layout != torch.strided
    ):
        raise ValueError("Expected a strided uint8 batch of shape [B, C, H, W] on CPU or CUDA.")
    if parameters.dtype != dtype or parameters.device != values.device or parameters.layout != torch.strided:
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
    thresholds = plan.thresholds
    _validate_batch(values, thresholds, torch.int16)
    if thresholds.shape != (len(values),):
        raise ValueError("Solarize requires one threshold per image.")
    if values.numel() == 0:
        return values.clone()
    if values.is_cpu:
        codes = torch.arange(256, dtype=torch.uint8, device=values.device)
        tables = torch.where(codes >= thresholds[:, None], ~codes, codes)
        # Only the temporary DLPack storage wrapper loses resizability when Albucore exports to NumPy.
        pixels = from_dlpack(values.resolve_neg().__dlpack__())
        return apply_uint8_lut(pixels, tensor_to_numpy_storage(tables))
    if values.numel() >= _MIN_CUDA_ELEMENTS and torch.version.cuda is not None:
        from . import _solarize_cuda

        if (result := _solarize_cuda.solarize(values, thresholds)) is not None:
            return result
    # Reuse the output as a 0/255 mask instead of allocating an inverted batch and a boolean condition.
    output = torch.empty_like(values)
    torch.ge(values, thresholds.view(len(values), 1, 1, 1), out=output)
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
    masks = plan.masks
    _validate_batch(values, masks, torch.uint8)
    if masks.shape == (len(values),):
        return values & masks.view(len(values), 1, 1, 1)
    if masks.shape == values.shape[:2]:
        return values & masks.view(*masks.shape, 1, 1)
    raise ValueError("Posterize requires one mask per image or one per image and channel.")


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
    masks = plan.masks
    _validate_batch(values, masks, torch.uint8)
    if masks.shape != (len(values),):
        raise ValueError("Invert requires one mask per image.")
    return values ^ masks.view(len(values), 1, 1, 1)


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
