"""Replay per-image color offsets and gains on collated PyTorch images."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.autograd.forward_ad import unpack_dual

from ._capture import is_captured, is_transformed
from ._sampling import _cuda_sampling

_Bounds = tuple[float, float] | list[float]
_IMAGE_RANK = 4
_RGB_CHANNELS = 3
_PAIR = 2
_MAX_CODE = 255
_MAX_GAIN = torch.finfo(torch.float32).max
_MAX_SIZE = torch.iinfo(torch.int64).max
_WORKSPACE_BYTES = 64 * 1024**2


@dataclass(frozen=True, slots=True, eq=False)
class RGBShiftPlan:
    """Normalized float32 offsets in R, G, B order, shaped (B, 3). Zero rows preserve the image.

    Keep shifts finite, in [-1, 1] and on the device of the batch.
    """

    shifts: torch.Tensor


@dataclass(frozen=True, slots=True, eq=False)
class MultiplicativeNoisePlan:
    """Finite, nonnegative float32 gains on the image device. Ones preserve the input.

    Use shape (B,) for a shared gain across an image or (B, C) for a gain per channel.
    """

    multipliers: torch.Tensor


def _positive_size(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("Batch size and channel count must be integers.")
    if not 1 <= value <= _MAX_SIZE:
        raise ValueError("Batch size and channel count must be positive int64 dimensions.")


def _number(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TypeError("Expected a real Python number.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Expected a finite value.")


def _bounds(pair: _Bounds, *, shift: bool) -> tuple[float, float]:
    if not isinstance(pair, (tuple, list)):
        raise TypeError("Expected a pair of numeric endpoints.")
    if len(pair) != _PAIR:
        raise ValueError("Expected exactly two endpoints.")
    low, high = pair
    _number(low)
    _number(high)
    if shift:
        if not -_MAX_CODE <= low <= high <= _MAX_CODE:
            raise ValueError("RGB shift bounds must be ordered and within [-255, 255].")
        if low < -1 or high > 1:
            return low / _MAX_CODE, high / _MAX_CODE
    elif not 0 <= low <= high <= _MAX_GAIN:
        raise ValueError("Gain bounds must be ordered, nonnegative and fit in float32.")
    return float(low), float(high)


def _sampling_device(device: torch.device | str, generator: torch.Generator) -> torch.device:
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


def _sample(
    shape: tuple[int, ...],
    device: torch.device | str,
    generator: torch.Generator,
    p: float,
    ranges: tuple[tuple[float, float], ...],
    *,
    shift: bool,
) -> torch.Tensor:
    _positive_size(shape[0])
    _number(p)
    if not 0 <= p <= 1:
        raise ValueError("Probability must be in [0, 1].")
    # An exact device match needs no parsing or current-device lookup.
    if (
        type(device) is torch.device
        and type(generator) is torch.Generator
        and device == generator.device
        and ((device.type == "cpu" and device.index is None) or (device.type == "cuda" and device.index is not None))
    ):
        target = device
    else:
        target = _sampling_device(device, generator)
    if generator is torch.default_generator or (
        target.type == "cuda"
        and target.index is not None
        and torch.cuda.default_generators
        and generator is torch.cuda.default_generators[target.index]
    ):
        raise ValueError("Sampling requires a private torch.Generator. Default generators are global.")
    # Reject impossible storage before changing CUDA state. Identity plans need no float64 draw.
    itemsize = torch.float32.itemsize if p == 0 else torch.float64.itemsize
    if math.prod(shape) > _MAX_SIZE // itemsize:
        raise ValueError("The requested control tensor exceeds the int64 storage limit.")
    if p == 0:
        return torch.full(shape, 0.0 if shift else 1.0, device=target, dtype=torch.float32)
    if target.type == "cpu":
        return _draw_controls(shape, target, generator, p, ranges, shift=shift)

    return _sample_cuda_controls(shape, target, generator, p, ranges, shift)


@_cuda_sampling
def _sample_cuda_controls(
    shape: tuple[int, ...],
    target: torch.device,
    generator: torch.Generator,
    p: float,
    ranges: tuple[tuple[float, float], ...],
    shift: bool,
) -> torch.Tensor:
    # A graphsafe alias may share the default generator's state. Keep that link intact on failure.
    private = generator.clone_state()
    controls = _draw_controls(shape, target, private, p, ranges, shift=shift)
    generator.graphsafe_set_state(private)
    return controls


def _draw_controls(
    shape: tuple[int, ...],
    target: torch.device,
    generator: torch.Generator,
    p: float,
    ranges: tuple[tuple[float, float], ...],
    *,
    shift: bool,
) -> torch.Tensor:
    # Scale before rounding. Narrow intervals can straddle a byte transition.
    draws = torch.rand(shape, device=target, generator=generator, dtype=torch.float64)
    if not shift or ranges[0] == ranges[1] == ranges[2]:
        low, high = ranges[0]
        draws.mul_(high - low).add_(low)
    else:
        for column, (low, high) in zip(draws.unbind(1), ranges, strict=True):
            column.mul_(high - low).add_(low)
    controls = draws.float()
    if p < 1:
        decisions = torch.rand(shape[0], device=target, generator=generator, dtype=torch.float64)
        skip = decisions >= p
        controls.masked_fill_(skip if controls.ndim == 1 else skip[:, None], 0.0 if shift else 1.0)
    return controls


def sample_rgb_shift(
    *,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator,
    r_shift_range: _Bounds = (-20, 20),
    g_shift_range: _Bounds = (-20, 20),
    b_shift_range: _Bounds = (-20, 20),
    p: float = 0.5,
) -> RGBShiftPlan:
    """Draw an independent color cast for each image to simulate changes in illumination while matching paired views
    with the same RGB offsets.

    Args:
        batch_size (int): Positive number of images.
        device (torch.device | str): CPU or CUDA device of the images and generator.
        generator (torch.Generator): Generator for offsets and selection. Default generators, including the
            one returned by torch.manual_seed, are rejected. After successful CUDA sampling with p > 0,
            the generator advances independently of other handles that shared its state.
            Serialize external uses of this generator with all CUDA batch draws.
        r_shift_range (_Bounds): Ordered red bounds as a tuple or list. Use normalized units in [-1, 1]
            unless either magnitude exceeds 1. Then both endpoints use pixel units in [-255, 255].
        g_shift_range (_Bounds): Green bounds follow the same rule. Each pair defaults to (-20, 20).
        b_shift_range (_Bounds): Blue bounds, normalized independently of the other two pairs.
        p (float): Selection probability per image in [0, 1], default 0.5. Zero consumes no random numbers.

    Returns:
        RGBShiftPlan: Normalized float32 offsets of shape (B, 3), zero for skipped rows.

    Raises:
        RuntimeError: If a callback reenters CUDA batch sampling on the same thread, even with another generator.

    Examples:
        >>> import torch
        >>> from albumentations.batch import sample_rgb_shift
        >>> rng = torch.Generator().manual_seed(137)
        >>> sample_rgb_shift(batch_size=4, device="cpu", generator=rng, r_shift_range=(-10, 5)).shifts.shape
        torch.Size([4, 3])

    """
    ranges = tuple(_bounds(pair, shift=True) for pair in (r_shift_range, g_shift_range, b_shift_range))
    return RGBShiftPlan(_sample((batch_size, _RGB_CHANNELS), device, generator, p, ranges, shift=True))


def sample_multiplicative_noise(
    *,
    batch_size: int,
    channels: int | None = None,
    device: torch.device | str,
    generator: torch.Generator,
    multiplier_range: _Bounds = (0.9, 1.1),
    per_channel: bool = False,
    p: float = 0.5,
) -> MultiplicativeNoisePlan:
    """Draw independent gains to model exposure variation across images, or vary the color balance with separate
    gains for each channel.

    Args:
        batch_size (int): Positive number of images.
        channels (int | None): Positive number of channels per image. Required only when per_channel=True.
            Omit it to sample one gain per image before the channel count is known.
        device (torch.device | str): CPU or CUDA device of the batch and generator.
        generator (torch.Generator): Generator for gains and selection. Default generators, including the
            one returned by torch.manual_seed, are rejected. After successful CUDA sampling with p > 0,
            the generator advances independently of other handles that shared its state.
            Serialize external uses of this generator with all CUDA batch draws.
        multiplier_range (_Bounds): Tuple or list of ordered, finite nonnegative bounds within float32
            range. Defaults to (0.9, 1.1).
        per_channel (bool): Draw a factor per channel if True, otherwise one per image. Defaults to False.
        p (float): Selection probability per image, in [0, 1]. Defaults to 0.5. Zero consumes no draws.

    Returns:
        MultiplicativeNoisePlan: Float32 gains of shape (B,) or (B, C). Skipped rows contain ones.

    Raises:
        RuntimeError: If a callback reenters CUDA batch sampling on the same thread, even with another generator.

    Examples:
        >>> import torch
        >>> from albumentations.batch import sample_multiplicative_noise
        >>> rng = torch.Generator().manual_seed(137)
        >>> sample_multiplicative_noise(batch_size=2, device="cpu", generator=rng).multipliers.shape
        torch.Size([2])
        >>> plan = sample_multiplicative_noise(batch_size=2, channels=5, device="cpu", generator=rng,
        ...                                    multiplier_range=(0.5, 1.5), per_channel=True)
        >>> plan.multipliers.shape
        torch.Size([2, 5])

    """
    if not isinstance(per_channel, bool):
        raise TypeError("per_channel must be a boolean.")
    if channels is not None:
        _positive_size(channels)
    shape: tuple[int, ...] = (batch_size,)
    if per_channel:
        if channels is None:
            raise ValueError("channels is required when per_channel=True.")
        shape = (batch_size, channels)
    limits = _bounds(multiplier_range, shift=False)
    return MultiplicativeNoisePlan(_sample(shape, device, generator, p, (limits,), shift=False))


def _primal(value: torch.Tensor) -> torch.Tensor:
    return value.detach() if value.requires_grad else unpack_dual(value).primal


def _validate(values: torch.Tensor, controls: torch.Tensor, *, shift: bool) -> None:
    if not isinstance(values, torch.Tensor) or not isinstance(controls, torch.Tensor):
        raise TypeError("Images and controls must be tensors.")
    if values.layout != torch.strided or values.ndim != _IMAGE_RANK or values.device.type not in {"cpu", "cuda"}:
        raise ValueError("Expected strided BCHW images on CPU or CUDA.")
    if values.dtype not in (torch.uint8, torch.float16, torch.float32):
        raise ValueError("Expected uint8, float16 or float32 images.")
    if controls.layout != torch.strided or controls.dtype != torch.float32 or controls.device != values.device:
        raise ValueError("Controls must be strided float32 tensors on the batch device.")
    size, channels = values.shape[:2]
    if channels < 1 or (shift and channels != _RGB_CHANNELS):
        raise ValueError("RGB shifts require three channels and gains require at least one channel.")
    if controls.shape != (size, channels) and (shift or controls.shape != (size,)):
        raise ValueError("Controls must match the batch and channel dimensions.")


def _active_byte_rows(controls: torch.Tensor, *, shift: bool) -> list[bool] | None:
    # Reading the plan is cheap on CPU. Traces and tensor transforms need data-independent control flow.
    if type(controls) is not torch.Tensor or is_captured():
        return None
    # A single gain per row needs no reduction, including per-channel plans for grayscale images.
    if controls.ndim == 1 or controls.size(1) == 1:
        return [gain != 1.0 for gain in controls.flatten().tolist()]
    return (controls != (0 if shift else 1)).any(dim=1).tolist()


def _apply_out_of_place(values: torch.Tensor, controls: torch.Tensor, *, shift: bool) -> torch.Tensor:
    # A Python loop over the batch would pin its size in an exported program.
    if torch.compiler.is_exporting():
        return _blend_controls(values, controls, shift=shift)
    # Blocks of images bound the FP32 intermediates without writing into a preallocated output.
    block_size = max(1, _WORKSPACE_BYTES // (math.prod(values.shape[1:]) * torch.float32.itemsize))
    blocks = [
        _blend_controls(values[start : start + block_size], controls[start : start + block_size], shift=shift)
        for start in range(0, values.shape[0], block_size)
    ]
    return torch.cat(blocks) if len(blocks) > 1 else blocks[0]


def _blend_controls(values: torch.Tensor, controls: torch.Tensor, *, shift: bool) -> torch.Tensor:
    if shift and values.dtype == torch.uint8:
        controls = (controls * _MAX_CODE).trunc()
    weights = controls.resolve_neg().view(values.size(0), -1, 1, 1)
    work = values.resolve_neg().float()
    work = work + weights if shift else work * weights
    work = work.clamp(0, _MAX_CODE if values.dtype == torch.uint8 else 1)
    return work.to(values.dtype, memory_format=torch.contiguous_format)


def _portable(values: torch.Tensor, controls: torch.Tensor, *, shift: bool) -> torch.Tensor:
    byte = values.dtype == torch.uint8
    if shift and byte:
        controls = (controls * _MAX_CODE).trunc_()
    output = torch.empty_like(values, memory_format=torch.contiguous_format)
    # Byte identities need neither clipping nor a float32 workspace, even for sub-code shifts.
    active = _active_byte_rows(controls, shift=shift) if byte and values.device.type == "cpu" else None
    if active is not None and not any(active):
        return output.copy_(values)
    weights = controls.resolve_neg().view(values.size(0), -1, 1, 1)
    if values.dtype == torch.float32:
        if values.is_neg():
            output.copy_(values)
            values = output
        if shift:
            torch.add(values, weights, out=output)
        else:
            torch.mul(values, weights, out=output)
        return output.clamp_(0, 1)

    # Bound promotion to one image. For a single image, split its first non-singleton axis.
    axis, length = 0, 1
    if values.size(0) == 1:
        axis = next((i for i, size in enumerate(values.shape) if size > 1), 0)
        length = (values.size(axis) + 1) // 2
    tile = torch.empty_like(values.narrow(axis, 0, length), memory_format=torch.contiguous_format, dtype=torch.float32)
    broadcast = weights.expand_as(values)
    for start in range(0, values.size(axis), length):
        if active is not None and axis == 0 and not active[start]:
            output[start].copy_(values[start])
            continue
        extent = min(length, values.size(axis) - start)
        work = tile.narrow(axis, 0, extent)
        # CPU half-to-float copy can read the physical sign of an unresolved negative view.
        work.copy_(values.narrow(axis, start, extent).resolve_neg())
        operand = broadcast.narrow(axis, start, extent)
        if shift:
            work.add_(operand)
        else:
            work.mul_(operand)
        work.clamp_(0, _MAX_CODE if byte else 1)
        output.narrow(axis, start, extent).copy_(work)
    return output


def _apply_primals(values: torch.Tensor, controls: torch.Tensor, *, shift: bool, compiling: bool) -> torch.Tensor:
    if values.dtype != torch.uint8:
        values = _primal(values)
    controls = _primal(controls)
    if values.numel() == 0:
        return values.clone()
    # torch.compile cannot trace the negative-bit queries of the float32 route.
    if compiling or is_transformed():
        return _apply_out_of_place(values, controls, shift=shift)
    return _portable(values, controls, shift=shift)


def _apply_gain_bias(values: torch.Tensor, controls: torch.Tensor, *, shift: bool) -> torch.Tensor:
    _validate(values, controls, shift=shift)
    # torch.compile cannot trace the inference mode query, so a compiled call always leaves the mode.
    compiling = torch.compiler.is_compiling()
    if compiling or torch.is_inference_mode_enabled():
        # A later training step must be able to save the result for backward.
        with torch.inference_mode(False):
            return _apply_primals(values, controls, shift=shift, compiling=compiling)
    return _apply_primals(values, controls, shift=shift, compiling=compiling)


def apply_rgb_shift(values: torch.Tensor, plan: RGBShiftPlan) -> torch.Tensor:
    """Apply one shared spatial offset per color channel to each RGB image. Reuse the offsets on paired crops of
    different sizes without resampling.

    Args:
        values (torch.Tensor): CPU or CUDA images (B, 3, H, W), uint8 or normalized float16/float32.
        plan (RGBShiftPlan): Finite float32 RGB offsets in [-1, 1] on the same device. For bytes, truncate
            255 times each offset toward zero before adding. Zero rows preserve their input.
            If you create or edit a plan, ensure every offset is finite and in range. To avoid a CUDA
            synchronization, this function checks tensor metadata only and does not validate offset values.

    Returns:
        torch.Tensor: Fresh, clipped images outside autograd with unchanged shape, dtype and device.
            Results remain usable for training after leaving inference mode. Neither input nor plan is modified.

    Examples:
        >>> import torch
        >>> from albumentations.batch import RGBShiftPlan, apply_rgb_shift
        >>> plan = RGBShiftPlan(torch.tensor([[0.25, 0., -0.25]]))
        >>> apply_rgb_shift(torch.full((1, 3, 1, 1), 0.5), plan).flatten().tolist()
        [0.75, 0.5, 0.25]
        >>> apply_rgb_shift(torch.ones(1, 3, 2, 4), plan)[0, :, 0, 0].tolist()
        [1.0, 1.0, 0.75]

    """
    if not isinstance(plan, RGBShiftPlan):
        raise TypeError("Expected an RGBShiftPlan.")
    return _apply_gain_bias(values, plan.shifts, shift=True)


def apply_multiplicative_noise(values: torch.Tensor, plan: MultiplicativeNoisePlan) -> torch.Tensor:
    """Multiply each image or channel by its own gain, then clip the result. Reuse a plan to keep exposure consistent
    across paired crops.

    Args:
        values (torch.Tensor): CPU or CUDA images (B, C, H, W), uint8 or normalized float16/float32.
            Requires at least one channel.
        plan (MultiplicativeNoisePlan): Finite nonnegative float32 gains on the same device, shaped (B,) or (B, C).
            A gain of one preserves a channel. All channels participate, including a fourth channel.
            If you create or edit a plan, ensure every gain is finite and nonnegative. To avoid a CUDA
            synchronization, this function checks tensor metadata only and does not validate gain values.

    Returns:
        torch.Tensor: Fresh images outside autograd with unchanged shape, dtype and device.
            Products use float32. Clip to [0, 1] for floats or [0, 255] for bytes and truncate fractional
            codes. Results remain usable for training after leaving inference mode. Neither input nor plan is modified.

    Examples:
        >>> import torch
        >>> from albumentations.batch import MultiplicativeNoisePlan, apply_multiplicative_noise
        >>> images = torch.full((1, 3, 1, 1), 3, dtype=torch.uint8)
        >>> scalar = MultiplicativeNoisePlan(torch.tensor([0.5]))
        >>> apply_multiplicative_noise(images, scalar).flatten().tolist()
        [1, 1, 1]
        >>> channels = MultiplicativeNoisePlan(torch.tensor([[0.0, 1.0, 2.0]]))
        >>> apply_multiplicative_noise(images, channels).flatten().tolist()
        [0, 3, 6]

    """
    if not isinstance(plan, MultiplicativeNoisePlan):
        raise TypeError("Expected a MultiplicativeNoisePlan.")
    return _apply_gain_bias(values, plan.multipliers, shift=False)
