"""CUDA kernel that applies one D4 symmetry per sample as a gather in a single pass."""

from functools import cache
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
ELEMENT_COUNT = 8
# Per element: source row = a*y + b*x + c*(size - 1) and source column = d*y + e*x + f*(size - 1), in the order
# e, r90, r180, r270, v, hvt, h, t.
SOURCE_COEFFICIENTS = (
    (1, 0, 0, 0, 1, 0),
    (0, 1, 0, -1, 0, 1),
    (-1, 0, 1, 0, -1, 1),
    (0, -1, 1, 1, 0, 0),
    (-1, 0, 1, 0, 1, 0),
    (0, -1, 1, -1, 0, 1),
    (1, 0, 0, 0, -1, 1),
    (0, 1, 0, 1, 0, 0),
)


@triton.jit
def _d4_kernel(
    values: tl.tensor,
    elements: tl.tensor,
    coefficients: tl.tensor,
    output: tl.tensor,
    elements_valid: tl.tensor,
    sample_size: tl.tensor,
    size: tl.tensor,
    element_count: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
    valid = index < sample_size
    element = tl.load(elements + row).to(tl.int64)
    if (element < 0) | (element >= element_count):
        tl.store(elements_valid, 0)
        element = element * 0
    x = index % size
    y = index // size % size
    plane = index // (size * size)
    table = coefficients + element * 6
    last = size - 1
    source_y = tl.load(table) * y + tl.load(table + 1) * x + tl.load(table + 2) * last
    source_x = tl.load(table + 3) * y + tl.load(table + 4) * x + tl.load(table + 5) * last
    value = tl.load(values + row * sample_size + plane * size * size + source_y * size + source_x, valid)
    tl.store(output + row * sample_size + index, value, valid)


@cache
def _coefficients(device: torch.device) -> Tensor:
    """Upload the source coefficient table once per device, so applications never copy it from the host."""
    return torch.tensor(SOURCE_COEFFICIENTS, dtype=torch.int64, device=device)


def d4(values: Tensor, elements: Tensor) -> Tensor:
    """Apply the D4 element `elements[i]` to sample `i` of a batch whose last two axes are square."""
    output = torch.empty_like(values)
    batch_size = values.size(0)
    sample_size = values.numel() // batch_size
    coefficients = _coefficients(values.device)
    elements_valid = torch.ones(1, dtype=torch.int32, device=values.device)
    with torch.cuda.device(values.device):
        _d4_kernel[(triton.cdiv(sample_size, BLOCK_SIZE), batch_size)](
            values,
            elements,
            coefficients,
            output,
            elements_valid,
            sample_size,
            values.size(-1),
            ELEMENT_COUNT,
            BLOCK_SIZE,
        )
    # PyTorch has no public asynchronous assertion, and reading the flag on the host would synchronize the stream.
    torch._assert_async(elements_valid)  # noqa: SLF001
    return output
