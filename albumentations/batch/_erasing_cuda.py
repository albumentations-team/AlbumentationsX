"""CUDA kernel that fills each sample's erased box in one pass."""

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
def _erasing_kernel(
    values: tl.tensor,
    boxes: tl.tensor,
    fill: tl.tensor,
    output: tl.tensor,
    sample_size: tl.tensor,
    height: tl.tensor,
    width: tl.tensor,
    block_size: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
    valid = index < sample_size
    top = tl.load(boxes + row * 4)
    bottom = tl.load(boxes + row * 4 + 1)
    left = tl.load(boxes + row * 4 + 2)
    right = tl.load(boxes + row * 4 + 3)
    y = index // width % height
    x = index % width
    inside = (y >= top) & (y < bottom) & (x >= left) & (x < right)
    value = tl.load(values + row * sample_size + index, valid)
    tl.store(output + row * sample_size + index, tl.where(inside, tl.load(fill), value), valid)


def erase(values: Tensor, boxes: Tensor, fill: Tensor) -> Tensor:
    """Copy every sample with its box replaced by `fill`, a one-element tensor of the input dtype."""
    output = torch.empty_like(values)
    batch_size = values.size(0)
    sample_size = values.numel() // batch_size
    with torch.cuda.device(values.device):
        _erasing_kernel[(triton.cdiv(sample_size, BLOCK_SIZE), batch_size)](
            values,
            boxes,
            fill,
            output,
            sample_size,
            values.size(-2),
            values.size(-1),
            BLOCK_SIZE,
        )
    return output
