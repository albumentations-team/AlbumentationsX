"""CUDA kernel that crops and bilinearly resizes one box per sample in a single pass."""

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


@triton.jit
def _pixel(base: tl.tensor, y: tl.tensor, x: tl.tensor, width: tl.tensor, valid: tl.tensor) -> tl.tensor:
    return tl.load(base + y.to(tl.int64) * width + x, valid).to(tl.float32)


@triton.jit
def _random_resized_crop_kernel(
    values: tl.tensor,
    boxes: tl.tensor,
    output: tl.tensor,
    height: tl.tensor,
    width: tl.tensor,
    out_height: tl.tensor,
    out_width: tl.tensor,
    inverse_out_height: tl.tensor,
    inverse_out_width: tl.tensor,
    in_sample_size: tl.tensor,
    out_sample_size: tl.tensor,
    round_to_integer: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
    valid = index < out_sample_size
    plane = index // (out_height * out_width)
    y = index // out_width % out_height
    x = index % out_width
    box = boxes + row * 4
    box_top = tl.load(box).to(tl.int64)
    box_left = tl.load(box + 1).to(tl.int64)
    top = tl.minimum(tl.maximum(box_top, 0), height - 1)
    left = tl.minimum(tl.maximum(box_left, 0), width - 1)
    bottom = tl.maximum(tl.minimum(box_top + tl.load(box + 2).to(tl.int64), height), top + 1)
    right = tl.maximum(tl.minimum(box_left + tl.load(box + 3).to(tl.int64), width), left + 1)
    span_y = (bottom - 1 - top).to(tl.float32)
    span_x = (right - 1 - left).to(tl.float32)
    scale_y = (bottom - top).to(tl.float32) * inverse_out_height
    scale_x = (right - left).to(tl.float32) * inverse_out_width
    source_y = tl.minimum(tl.maximum((y.to(tl.float32) + 0.5) * scale_y - 0.5, 0.0), span_y)
    source_x = tl.minimum(tl.maximum((x.to(tl.float32) + 0.5) * scale_x - 0.5, 0.0), span_x)
    offset_y = source_y.to(tl.int64)
    offset_x = source_x.to(tl.int64)
    y0 = top + offset_y
    x0 = left + offset_x
    y1 = tl.minimum(y0 + 1, bottom - 1)
    x1 = tl.minimum(x0 + 1, right - 1)
    fraction_y = source_y - offset_y.to(tl.float32)
    fraction_x = source_x - offset_x.to(tl.float32)
    base = values + row * in_sample_size + plane * height * width
    upper = _pixel(base, y0, x0, width, valid) * (1.0 - fraction_x) + _pixel(base, y0, x1, width, valid) * fraction_x
    lower = _pixel(base, y1, x0, width, valid) * (1.0 - fraction_x) + _pixel(base, y1, x1, width, valid) * fraction_x
    result = upper * (1.0 - fraction_y) + lower * fraction_y
    if round_to_integer:
        result = result + 0.5
    tl.store(output + row * out_sample_size + index, result.to(output.dtype.element_ty), valid)


def random_resized_crop(values: Tensor, boxes: Tensor, size: tuple[int, int]) -> Tensor:
    """Resize each sample's box to `size` with bilinear interpolation.

    `boxes` is an int32 (B, 4) tensor of (top, left, height, width) in input pixels; boxes are clipped to the image
    inside the kernel. Sample positions use float32 arithmetic and uint8 results are rounded half up.
    """
    batch_size, channels, height, width = values.shape
    output = torch.empty((batch_size, channels, *size), dtype=values.dtype, device=values.device)
    out_sample_size = channels * size[0] * size[1]
    with torch.cuda.device(values.device):
        _random_resized_crop_kernel[(triton.cdiv(out_sample_size, BLOCK_SIZE), batch_size)](
            values,
            boxes,
            output,
            height,
            width,
            size[0],
            size[1],
            1.0 / size[0],
            1.0 / size[1],
            channels * height * width,
            out_sample_size,
            values.dtype is torch.uint8,
            BLOCK_SIZE,
            enable_fp_fusion=False,
        )
    return output
