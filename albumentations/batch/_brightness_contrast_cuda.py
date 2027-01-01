"""CUDA kernel that applies per-sample contrast and brightness in one pass."""

from collections.abc import Callable
from contextlib import suppress
from functools import lru_cache
from importlib import import_module
from typing import Any, cast

import torch
from torch import Tensor

from . import _brightness_contrast_indices as indices
from .brightness_contrast import _warn_volume_fallback

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")

_plane_indices = triton.jit(indices.plane_indices)
_slice_plane = triton.jit(indices.slice_plane)
_blend_indices = triton.jit(indices.blend_indices)

COMPILATION_ERRORS: tuple[type[Exception], ...] = (import_module("triton.compiler.errors").CompilationError,)
if ptxas_error := getattr(import_module("triton.runtime.errors"), "PTXASError", None):
    COMPILATION_ERRORS += (ptxas_error,)

BLOCK_SIZE = 1024
MAX_BATCH_SIZE = 2**16 - 1
SPLITS = 16
# Keep the roundoff from serial positive FP32 additions below 2e-6 of full scale.
_MAX_SERIAL_TERMS = 32


@triton.jit
def _brightness_contrast_kernel(
    values: tl.tensor,
    contrast: tl.tensor,
    offset: tl.tensor,
    brightness: tl.tensor,
    output: tl.tensor,
    sample_size: tl.tensor,
    top: tl.constexpr,
    floor_between: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
    valid = index < sample_size
    value = tl.load(values + row * sample_size + index, valid).to(tl.float32)
    contrasted = tl.minimum(tl.maximum(value * tl.load(contrast + row) + tl.load(offset + row), 0.0), top)
    if floor_between:
        contrasted = tl.floor(contrasted)
    result = tl.minimum(tl.maximum(contrasted * tl.load(brightness + row), 0.0), top)
    tl.store(output + row * sample_size + index, result.to(output.dtype.element_ty), valid)


@triton.jit
def _partial_sums_kernel(
    values: tl.tensor,
    partial: tl.tensor,
    plane_size: tl.tensor,
    chunk: tl.tensor,
    splits: tl.tensor,
    block_size: tl.constexpr,
) -> None:
    plane = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    total = tl.zeros([block_size], dtype=tl.float32)
    for offset in range(0, chunk, block_size):
        index = split * chunk + offset + tl.arange(0, block_size).to(tl.int64)
        total += tl.load(values + plane * plane_size + index, index < plane_size, other=0).to(tl.float32)
    tl.store(partial + plane * splits + split, tl.sum(total, axis=0))


def channel_means(values: Tensor) -> Tensor:
    """Return the mean of every sample's channel planes as a float32 (B, C) tensor without widening the input."""
    plane_size = values.size(-1) * values.size(-2)
    plane_count = values.numel() // plane_size
    chunk = triton.cdiv(triton.cdiv(plane_size, SPLITS), BLOCK_SIZE) * BLOCK_SIZE
    partial = torch.empty((plane_count, SPLITS), dtype=torch.float32, device=values.device)
    with torch.cuda.device(values.device):
        _partial_sums_kernel[(plane_count, SPLITS)](values, partial, plane_size, chunk, SPLITS, BLOCK_SIZE)
    return (partial.sum(dim=1) / plane_size).view(values.size(0), -1)


def brightness_contrast(values: Tensor, contrast: Tensor, offset: Tensor, brightness: Tensor) -> Tensor:
    """Apply `clip(brightness * clip(contrast * x + offset))` per sample with float32 arithmetic.

    uint8 inputs floor the intermediate and truncate the result, matching torchvision's sequential uint8 operations.
    """
    output = torch.empty_like(values)
    batch_size = values.size(0)
    is_uint8 = values.dtype is torch.uint8
    with torch.cuda.device(values.device):
        _brightness_contrast_kernel[(triton.cdiv(values.numel() // batch_size, BLOCK_SIZE), batch_size)](
            values,
            contrast,
            offset,
            brightness,
            output,
            values.numel() // batch_size,
            255.0 if is_uint8 else 1.0,
            is_uint8,
            BLOCK_SIZE,
            enable_fp_fusion=False,
        )
    return output


_MAX_GRID_X = 2**31 - 1
_Launch = Callable[..., None]


@triton.jit
def _wide_plane_sums_kernel(
    values: tl.tensor,
    partial: tl.tensor,
    plane_size: tl.tensor,
    chunk: tl.tensor,
    splits: tl.tensor,
    block_size: tl.constexpr,
) -> None:
    plane = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    start, remaining, target = _plane_indices(plane, split, plane_size, chunk, splits)
    total = tl.zeros([block_size], dtype=tl.float64)
    for offset in range(0, chunk, block_size):
        lane = offset + tl.arange(0, block_size).to(tl.int64)
        total += tl.load(values + start + lane, lane < remaining, other=0).to(tl.float64)
    tl.store(partial + target, tl.sum(total, axis=0).to(tl.float32))


@triton.jit
def _slice_offsets_kernel(
    partial: tl.tensor,
    contrast: tl.tensor,
    offsets: tl.tensor,
    pixels: tl.tensor,
    channels: tl.tensor,
    depth: tl.tensor,
    splits: tl.constexpr,
) -> None:
    index = tl.program_id(0).to(tl.int64)
    row = index // depth
    positions = tl.arange(0, splits).to(tl.int64)
    sums = tl.zeros([splits], tl.float32)
    for channel in range(channels):
        rgb = tl.where(channel == 0, 0.299, tl.where(channel == 1, 0.587, 0.114))
        weight = tl.where(channels == 3, rgb, 1.0 / channels)
        plane = _slice_plane(index, channel, channels, depth)
        sums += weight * tl.load(partial + plane * splits + positions)
    mean = tl.sum(sums, 0) / pixels
    tl.store(offsets + index, mean * (1.0 - tl.load(contrast + row)))


@triton.jit
def _volume_blend_kernel(
    values: tl.tensor,
    brightness: tl.tensor,
    contrast: tl.tensor,
    offsets: tl.tensor,
    output: tl.tensor,
    pixels: tl.tensor,
    channels: tl.tensor,
    depth: tl.tensor,
    count: tl.tensor,
    block_size: tl.constexpr,
) -> None:
    index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
    valid = index < count
    row, offset = _blend_indices(index, pixels, channels, depth)
    value = tl.load(values + index, valid, other=0.0).to(tl.float32)
    shifted = value * tl.load(contrast + row, valid, other=0.0) + tl.load(offsets + offset, valid, other=0.0)
    scaled = tl.minimum(tl.maximum(shifted, 0.0), 1.0) * tl.load(brightness + row, valid, other=0.0)
    tl.store(output + index, tl.minimum(tl.maximum(scaled, 0.0), 1.0), valid)


def _volume_chunk(pixels: int) -> int:
    return ((pixels + SPLITS * BLOCK_SIZE - 1) // (SPLITS * BLOCK_SIZE)) * BLOCK_SIZE


def _volume_grid_fits(planes: int, blocks: int) -> bool:
    return 0 < planes <= _MAX_GRID_X and 0 < blocks <= _MAX_GRID_X and SPLITS <= MAX_BATCH_SIZE


def _synchronous_compiler() -> bool:
    if getattr(triton, "AsyncCompileMode", None) is None:
        return True
    compiler = getattr(triton.runtime, "_async_compile", None)
    read_mode = getattr(getattr(compiler, "active_mode", None), "get", None)
    return callable(read_mode) and read_mode() is None


class _VolumeUnavailableError(RuntimeError):
    """A cache hook cancelled compilation before launch."""


def _prepare_launch(kernel: Any, grid: tuple[int, int, int], *args: Any) -> _Launch:
    compiled = kernel.warmup(*args, grid=grid, enable_fp_fusion=False)
    if compiled is None:
        raise _VolumeUnavailableError
    # Indexing the compiled kernel resolves its driver handles without launching.
    return cast("_Launch", compiled[grid])


@lru_cache(maxsize=256)
def _volume_kernels(
    device: torch.device,
    shape: torch.Size,
) -> tuple[_Launch, _Launch, _Launch]:
    """Prepare a complete set of launches. Cache only successes on this device."""
    batch, channels, depth, height, width = shape
    pixels = height * width
    planes = batch * channels * depth
    count = planes * pixels
    chunk = _volume_chunk(pixels)
    fp32 = torch.float32
    with torch.cuda.device(device):
        # Long lanes can lose every small contribution after a bright region. Widen only the
        # register sums, keeping the existing FP32 partials, grid and workspace.
        reduce_planes = _prepare_launch(
            _wide_plane_sums_kernel if chunk > BLOCK_SIZE * _MAX_SERIAL_TERMS else _partial_sums_kernel,
            (planes, SPLITS, 1),
            torch.float16,
            fp32,
            pixels,
            chunk,
            SPLITS,
            BLOCK_SIZE,
        )
        reduce_channels = _prepare_launch(
            _slice_offsets_kernel,
            (batch * depth, 1, 1),
            fp32,
            fp32,
            fp32,
            pixels,
            1 if channels > _MAX_SERIAL_TERMS else channels,
            depth,
            SPLITS,
        )
        blend = _prepare_launch(
            _volume_blend_kernel,
            (triton.cdiv(count, BLOCK_SIZE), 1, 1),
            torch.float16,
            fp32,
            fp32,
            fp32,
            torch.float16,
            pixels,
            channels,
            depth,
            count,
            BLOCK_SIZE,
        )
    return reduce_planes, reduce_channels, blend


def _reset_tool_lookups() -> None:
    # Some Triton versions cache a broken CC or a failed ptxas version probe.
    # Missing cache hooks must not prevent a portable retry.
    for module, lookup in (("triton.runtime.build", "_find_compiler"), ("triton.knobs", "NvidiaTool")):
        with suppress(Exception):
            tool = getattr(import_module(module), lookup)
            if lookup == "NvidiaTool":
                tool = tool.from_path
            tool.cache_clear()


def _prepare_volume(values: Tensor) -> tuple[_Launch, _Launch, _Launch] | None:
    # Backend discovery, compilation and driver binding are optional. Never retry a launch.
    with suppress(Exception):
        planes = values.size(0) * values.size(1) * values.size(2)
        if not _volume_grid_fits(planes, triton.cdiv(values.numel(), BLOCK_SIZE)) or not _synchronous_compiler():
            return None
        return _volume_kernels(values.device, values.shape)
    _reset_tool_lookups()
    _warn_volume_fallback("kernel preparation")
    return None


def apply_volume(values: Tensor, brightness: Tensor, contrast: Tensor) -> Tensor | None:
    """Use three precompiled launches for a contiguous float16 volume or decline before allocating the output."""
    batch, channels, depth, height, width = values.shape
    pixels = height * width
    count = values.numel()
    # warmup with dtype arguments assumes 16-byte-aligned pointers, including offset views.
    if any(tensor.data_ptr() % 16 for tensor in (values, brightness, contrast)):
        return None
    kernels = _prepare_volume(values)
    if kernels is None:
        return None
    reduce_planes, reduce_channels, blend = kernels
    partial = torch.empty((batch, channels, depth, SPLITS), device=values.device, dtype=torch.float32)
    offsets = torch.empty((batch, depth), device=values.device, dtype=torch.float32)
    result = torch.empty_like(values)
    chunk = _volume_chunk(pixels)
    with torch.cuda.device(values.device):
        reduce_planes(values, partial, pixels, chunk, SPLITS, BLOCK_SIZE)
        # Average non-RGB partials in parallel before the slice reduction. This adds
        # only B * D * SPLITS floats and keeps small channels next to much larger ones.
        if channels > _MAX_SERIAL_TERMS:
            partial = partial.mean(dim=1, keepdim=True)
        reduce_channels(partial, contrast, offsets, pixels, partial.size(1), depth, SPLITS)
        blend(values, brightness, contrast, offsets, result, pixels, channels, depth, count, BLOCK_SIZE)
    return result
