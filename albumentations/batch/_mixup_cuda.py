"""CUDA kernel that blends each sample with its donor in one pass."""

from importlib import import_module
from typing import Any

import torch
from torch import Tensor

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")
libdevice: Any = import_module("triton.language.extra.libdevice")

COMPILATION_ERRORS: tuple[type[Exception], ...] = (import_module("triton.compiler.errors").CompilationError,)
if ptxas_error := getattr(import_module("triton.runtime.errors"), "PTXASError", None):
    COMPILATION_ERRORS += (ptxas_error,)

BLOCK_SIZE = 1024
MAX_BATCH_SIZE = 2**16 - 1


@triton.jit
def _lerp(start: tl.tensor, end: tl.tensor, weight: tl.tensor) -> tl.tensor:
    """Match `torch.lerp`: interpolate from the nearer endpoint to keep both endpoints exact."""
    difference = end - start
    from_start = tl.fma(weight, difference, start)
    from_end = tl.fma(-difference, 1.0 - weight, end)
    return tl.where(tl.abs(weight) < 0.5, from_start, from_end)


@triton.jit
def _mixup_kernel(
    values: tl.tensor,
    donors: tl.tensor,
    recipient_weights: tl.tensor,
    donor_weights: tl.tensor,
    output: tl.tensor,
    donors_valid: tl.tensor,
    sample_size: tl.tensor,
    batch_size: tl.tensor,
    width: tl.tensor,
    flip_donor: tl.constexpr,
    round_to_uint8: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    row = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
    valid = index < sample_size
    donor = tl.load(donors + row).to(tl.int64)
    donor = tl.where(donor < 0, donor + batch_size, donor)
    if (donor < 0) | (donor >= batch_size):
        # Report the invalid plan and read the first row so no load leaves the tensor.
        tl.store(donors_valid, 0)
        donor = donor * 0
    recipient = tl.load(values + row * sample_size + index, valid, other=0).to(tl.float32)
    if flip_donor:
        column = index % width
        source = index - column + (width - 1 - column)
        paired = tl.load(values + donor * sample_size + source, valid, other=0).to(tl.float32)
        mixed = _lerp(paired, recipient, tl.load(recipient_weights + row))
    else:
        paired = tl.load(values + donor * sample_size + index, valid, other=0).to(tl.float32)
        mixed = _lerp(recipient, paired, tl.load(donor_weights + row))
    if round_to_uint8:
        mixed = tl.minimum(tl.maximum(libdevice.rint(mixed), 0.0), 255.0)
    tl.store(output + row * sample_size + index, mixed.to(output.dtype.element_ty), valid)


def mixup(
    values: Tensor,
    donors: Tensor,
    recipient_weights: Tensor,
    donor_weights: Tensor,
    *,
    flip_donor: bool,
) -> Tensor:
    """Write the blend of every contiguous sample with its donor straight into the result.

    A donor outside [-batch_size, batch_size) trips a device-side assertion after the launch, like an out-of-range
    gather, without synchronizing the host.
    """
    output = torch.empty_like(values)
    donors_valid = torch.ones(1, dtype=torch.int32, device=values.device)
    batch_size = values.size(0)
    sample_size = values.numel() // batch_size
    with torch.cuda.device(values.device):
        _mixup_kernel[(triton.cdiv(sample_size, BLOCK_SIZE), batch_size)](
            values,
            donors,
            recipient_weights,
            donor_weights,
            output,
            donors_valid,
            sample_size,
            batch_size,
            values.size(-1),
            flip_donor,
            values.dtype is torch.uint8,
            BLOCK_SIZE,
            enable_fp_fusion=False,
        )
    # PyTorch has no public asynchronous assertion; reading the flag on the host would synchronize the stream.
    torch._assert_async(donors_valid)  # noqa: SLF001
    return output
