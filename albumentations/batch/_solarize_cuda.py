"""Optional single-pass solarization using the CUDA Python bindings shipped with CUDA builds of PyTorch."""

from __future__ import annotations

import ctypes
import logging
from importlib import import_module
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_THREADS = 256
_BLOCK_BYTES = 4096
_MAX_GRID_Y = 65535
_MAX_GRID_X = 2**31 - 1
_ARGUMENT_TYPES = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong)
_LOGGER = logging.getLogger(__name__)
_LOCK = Lock()

_SOURCE = b"""
using Size = unsigned long long;
using Byte = unsigned char;

extern "C" __global__ void solarize(
    const Byte* input, const short* thresholds, Byte* output, Size size
) {
    const Size image = Size(blockIdx.y) * size;
    const Byte* src = input + image;
    Byte* dst = output + image;
    const Size base = Size(blockIdx.x) * 4096;
    const int cutoff = max(0, int(thresholds[blockIdx.y]));
    if (base + 4096 <= size && ((Size(src) | Size(dst)) & 3) == 0) {
        // Each unsigned byte comparison yields 0xff or 0x00. XOR flips only the selected bytes.
        const unsigned packed = cutoff * 0x01010101u;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int index = threadIdx.x + 256 * step;
            const unsigned word = reinterpret_cast<const unsigned*>(src + base)[index];
            reinterpret_cast<unsigned*>(dst + base)[index] =
                cutoff > 255 ? word : word ^ __vcmpgeu4(word, packed);
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            const Size index = base + step * 256 + threadIdx.x;
            if (index < size) {
                Byte code = src[index];
                dst[index] = code >= cutoff ? 255 - code : code;
            }
        }
    }
}
"""


class _Kernel(NamedTuple):
    module: Any
    function: Any
    launch: Callable[..., tuple[Any]]


_KERNELS: dict[torch.device, _Kernel | None] = {}


class _UnavailableError(RuntimeError):
    """The device cannot prepare this optional kernel."""


_SETUP_FAILURES = {
    "NVRTC_ERROR_INVALID_OPTION",
    "NVRTC_ERROR_COMPILATION",
    "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE",
    "CUDA_ERROR_INVALID_IMAGE",
    "CUDA_ERROR_NO_BINARY_FOR_GPU",
    "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
    "CUDA_ERROR_NOT_FOUND",
    "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND",
    "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED",
}


def _check(status: Any, *, preparing: bool = False) -> None:
    if status:
        reason = f"Solarize failed with {status.name}"
        if status.name == "NVRTC_ERROR_OUT_OF_MEMORY":
            raise MemoryError(reason)
        if status.name == "CUDA_ERROR_OUT_OF_MEMORY":
            raise torch.cuda.OutOfMemoryError(reason)
        if preparing and status.name in _SETUP_FAILURES:
            raise _UnavailableError(reason)
        raise RuntimeError(reason)


def _compile(rtc: ModuleType, arch: bytes) -> bytearray:
    status, program = rtc.nvrtcCreateProgram(_SOURCE, b"solarize.cu", 0, [], [])
    _check(status, preparing=True)
    try:
        _check(rtc.nvrtcCompileProgram(program, 1, [arch])[0], preparing=True)
        status, size = rtc.nvrtcGetCUBINSize(program)
        _check(status, preparing=True)
        code = bytearray(size)
        _check(rtc.nvrtcGetCUBIN(program, code)[0], preparing=True)
        return code
    finally:
        _check(rtc.nvrtcDestroyProgram(program)[0])


def _load(driver: ModuleType, code: bytearray) -> _Kernel:
    status, module = driver.cuModuleLoadData(code)
    _check(status, preparing=True)
    try:
        status, function = driver.cuModuleGetFunction(module, b"solarize")
        _check(status, preparing=True)
        return _Kernel(module, function, driver.cuLaunchKernel)
    except BaseException:
        _check(driver.cuModuleUnload(module)[0])
        raise


def _prepare(device: torch.device) -> _Kernel | None:
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"--gpu-architecture=sm_{major}{minor}".encode()
    try:
        driver = import_module("cuda.bindings.driver")
        rtc = import_module("cuda.bindings.nvrtc")
        finder = import_module("cuda.pathfinder")
        try:
            return _load(driver, _compile(rtc, arch))
        except finder.DynamicLibNotFoundError as error:
            raise _UnavailableError(str(error)) from error
    except (ImportError, _UnavailableError) as error:
        reason = str(error)
    except OSError as error:
        reason = str(error)
        if not isinstance(error, FileNotFoundError) and "no such file" not in reason.lower():
            raise
    _LOGGER.warning("Using PyTorch for Solarize on %s because NVRTC is unavailable: %s", device, reason)
    return None


def _kernel(device: torch.device) -> _Kernel | None:
    if device not in _KERNELS:
        with _LOCK:
            if device not in _KERNELS:
                _KERNELS[device] = _prepare(device)
    return _KERNELS[device]


def solarize(values: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor | None:
    """Prepare before allocating any output. An execution failure must never enter the fallback."""
    batch_size = len(values)
    if (
        batch_size > _MAX_GRID_Y
        or not values.is_contiguous()
        or not thresholds.is_contiguous()
        or values.is_neg()
        or thresholds.is_neg()
    ):
        return None
    image_size = values.numel() // batch_size
    blocks = (image_size + _BLOCK_BYTES - 1) // _BLOCK_BYTES
    if blocks > _MAX_GRID_X:
        return None
    with torch.cuda.device(values.device):
        kernel = _kernel(values.device)
        if kernel is None:
            return None
        output = torch.empty_like(values)
        args = (values.data_ptr(), thresholds.data_ptr(), output.data_ptr(), image_size)
        stream = torch.cuda.current_stream().cuda_stream
        (status,) = kernel.launch(
            kernel.function, blocks, batch_size, 1, _THREADS, 1, 1, 0, stream, (args, _ARGUMENT_TYPES), 0
        )
        _check(status)
        return output
