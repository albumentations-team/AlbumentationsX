"""CUDA kernel that blends each sample with its donor in one pass."""

from importlib import import_module
from threading import RLock
from time import monotonic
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
    weight = tl.load(recipient_weights + row)
    if flip_donor:
        column = index % width
        source = index - column + (width - 1 - column)
        paired = tl.load(values + donor * sample_size + source, valid, other=0).to(tl.float32)
        if values.dtype.element_ty.is_bf16() or values.dtype.element_ty.is_fp32():
            # Match mul_ followed by addcmul; subtracting finite opposite-sign endpoints in lerp can overflow FP32.
            mixed = tl.fma(recipient, weight, paired * (1.0 - weight))
        else:
            mixed = _lerp(paired, recipient, weight)
    else:
        paired = tl.load(values + donor * sample_size + index, valid, other=0).to(tl.float32)
        mixed = _lerp(recipient, paired, 1.0 - weight)
    if round_to_uint8:
        mixed = tl.minimum(tl.maximum(libdevice.rint(mixed), 0.0), 255.0)
    tl.store(output + row * sample_size + index, mixed.to(output.dtype.element_ty), valid)


# Triton chooses the interpreter or JIT when decorating the kernel. Only the JIT needs the driver.
_USES_JIT = isinstance(_mixup_kernel, getattr(triton.runtime, "JITFunction", ()))
_DRIVER_LOCK = RLock()
_DRIVER_RETRY_AT: dict[torch.device, float] = {}
_DRIVER_RETRY_SECONDS = 1.0


def _missing_driver_dependency(error: RuntimeError | AssertionError) -> bool:
    """Identify Triton's own discovery errors, even when a custom build hook uses the same message."""
    tb = error.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    origin = (tb.tb_frame.f_globals.get("__name__"), tb.tb_frame.f_code.co_qualname)
    if type(error) is RuntimeError and origin == ("triton.runtime.build", "_find_compiler"):
        return str(error).startswith("Failed to find C compiler.")
    return (
        type(error) is AssertionError
        and origin == ("triton.backends.nvidia.driver", "libcuda_dirs")
        and str(error).partition("\n")[0] == "libcuda.so cannot found!"
    )


def _driver_available(device: torch.device) -> bool:
    """Share a one-second pause after failed discovery across images and targets on this device."""
    # Triton initializes a process-wide driver. Only serialize the probe, never the kernel launch.
    with _DRIVER_LOCK:
        retry_at = _DRIVER_RETRY_AT.get(device)
        if retry_at is not None and monotonic() < retry_at:
            return False
        try:
            _ = triton.runtime.driver.active
        except (RuntimeError, AssertionError) as error:
            if not _missing_driver_dependency(error):
                raise
            _DRIVER_RETRY_AT[device] = monotonic() + _DRIVER_RETRY_SECONDS
            return False
        if retry_at is not None:
            _DRIVER_RETRY_AT.pop(device, None)
        return True


def mixup(
    values: Tensor,
    donors: Tensor,
    recipient_weights: Tensor,
    *,
    flip_donor: bool,
) -> Tensor | None:
    """Write the blend of every dense sample with its donor straight into the result.

    A donor outside [-batch_size, batch_size) trips a device-side assertion after the launch, like an out-of-range
    gather, without synchronizing the host. Returns None while driver prerequisites are unavailable, during
    the retry pause or if a cache hook cancels the launch.
    """
    batch_size = values.size(0)
    sample_size = values.numel() // batch_size
    device = values.device
    with torch.cuda.device(device):
        if _USES_JIT and not _driver_available(device):
            return None
        output = torch.empty_like(values)
        donors_valid = torch.ones(1, dtype=torch.int32, device=device)
        launched = _mixup_kernel[(triton.cdiv(sample_size, BLOCK_SIZE), batch_size)](
            values,
            donors,
            recipient_weights,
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
    if launched is None:
        return None
    # PyTorch has no public asynchronous assertion; reading the flag on the host would synchronize the stream.
    torch._assert_async(donors_valid)  # noqa: SLF001
    return output


def can_compile() -> bool:
    """Bypass fused launch inside AsyncCompileMode, where a failed future poisons retries."""
    if getattr(triton, "AsyncCompileMode", None) is None:
        return True
    compiler = getattr(triton.runtime, "_async_compile", None)
    get_mode = getattr(getattr(compiler, "active_mode", None), "get", None)
    return callable(get_mode) and get_mode() is None
