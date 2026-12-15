"""CUDA kernel that pastes each donor box into its recipient in one pass."""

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
def _cutmix_kernel(
    values: tl.tensor,
    donors: tl.tensor,
    boxes: tl.tensor,
    output: tl.tensor,
    donors_valid: tl.tensor,
    sample_size: tl.tensor,
    batch_size: tl.tensor,
    height: tl.tensor,
    width: tl.tensor,
    block_size: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
    valid = index < sample_size
    donor = tl.load(donors + row).to(tl.int64)
    donor = tl.where(donor < 0, donor + batch_size, donor)
    if (donor < 0) | (donor >= batch_size):
        # Report the invalid plan and read the recipient so no load leaves the tensor.
        tl.store(donors_valid, 0)
        donor = row
    top = tl.load(boxes + row * 4)
    bottom = tl.load(boxes + row * 4 + 1)
    left = tl.load(boxes + row * 4 + 2)
    right = tl.load(boxes + row * 4 + 3)
    y = index // width % height
    x = index % width
    inside = (y >= top) & (y < bottom) & (x >= left) & (x < right)
    source = tl.where(inside, donor, row)
    tl.store(output + row * sample_size + index, tl.load(values + source * sample_size + index, valid), valid)


def cutmix(values: Tensor, donors: Tensor, boxes: Tensor) -> Tensor:
    """Copy every sample and replace its box with the donor's pixels, reading each element once.

    A donor outside [-batch_size, batch_size) trips a device-side assertion after the launch without synchronizing
    the host.
    """
    output = torch.empty_like(values)
    donors_valid = torch.ones(1, dtype=torch.int32, device=values.device)
    batch_size = values.size(0)
    sample_size = values.numel() // batch_size
    with torch.cuda.device(values.device):
        _cutmix_kernel[(triton.cdiv(sample_size, BLOCK_SIZE), batch_size)](
            values,
            donors,
            boxes,
            output,
            donors_valid,
            sample_size,
            batch_size,
            values.size(-2),
            values.size(-1),
            BLOCK_SIZE,
        )
    # PyTorch has no public asynchronous assertion; reading the flag on the host would synchronize the stream.
    torch._assert_async(donors_valid)  # noqa: SLF001
    return output
