"""CUDA kernel that applies per-sample contrast and brightness in one pass."""

from importlib import import_module
from typing import Any

import torch
from torch import Tensor

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")

COMPILATION_ERRORS: tuple[type[Exception], ...] = (import_module("triton.compiler.errors").CompilationError,)
if ptxas_error := getattr(import_module("triton.runtime.errors"), "PTXASError", None):
    COMPILATION_ERRORS += (ptxas_error,)

BLOCK_SIZE = 1024
MAX_BATCH_SIZE = 2**16 - 1
SPLITS = 16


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
