"""Compile header-free batch kernels with the runtime compiler shipped with PyTorch."""

import ctypes
import logging
from collections.abc import Callable
from functools import cache
from threading import Lock
from typing import NamedTuple

import torch
from torch.cuda import _utils as cuda_utils

from ._rtc_errors import _NVRTC_SETUP_UNAVAILABLE, _check_cuda_setup, _check_nvrtc, _is_allocation_error, _RtcSetupError

THREADS_PER_BLOCK = 128
_COMPILE_LOCK = Lock()
_Runtime = tuple[ctypes.CDLL, ctypes.CDLL, bytes, bool]
_LOGGER = logging.getLogger(__name__)


class Kernels(NamedTuple):
    """Entry points from one module, kept loaded for the lifetime of the cache."""

    functions: tuple[ctypes.c_void_p, ...]
    launch: Callable[..., int]


_KERNELS: dict[tuple[str, torch.device], Kernels] = {}


def _check_launch(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"GPU batch {operation} failed with status {status}")


def _target(rtc: ctypes.CDLL, device: torch.device) -> tuple[bytes, bool]:
    """Return the compiler target and whether to extract a native binary."""
    props = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        return f"--offload-arch={props.gcnArchName}".encode(), True

    arch = f"{props.major}{props.minor}"
    count = ctypes.c_int()
    _check_nvrtc(rtc.nvrtcGetNumSupportedArchs(ctypes.byref(count)), "compiler architecture query")
    supported = (ctypes.c_int * count.value)()
    _check_nvrtc(rtc.nvrtcGetSupportedArchs(supported), "compiler architecture query")
    capability = int(arch)
    if capability in supported:
        return f"--gpu-architecture=sm_{arch}".encode(), True
    # A newer GPU can JIT PTX from the latest compatible architecture known to this NVRTC.
    virtual = max((arch for arch in supported if arch <= capability), default=0)
    if not virtual:
        raise RuntimeError(f"NVRTC cannot target the GPU's compute capability {arch}")
    return f"--gpu-architecture=compute_{virtual}".encode(), False


@cache
def get_runtime(device: torch.device) -> _Runtime | None:
    try:
        rtc = cuda_utils._get_gpu_rtc_library()  # noqa: SLF001
        driver = cuda_utils._get_gpu_runtime_library()  # noqa: SLF001
        target, native = _target(rtc, device)
    except torch.OutOfMemoryError:
        raise
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
        if isinstance(error, OSError) and _is_allocation_error(error):
            raise
        _LOGGER.warning(
            "Batch operations are using PyTorch on %s because the GPU runtime compiler is unavailable: %s",
            device,
            str(error),
        )
        return None
    return rtc, driver, target, native


def _compile(source: str, rtc: ctypes.CDLL, target: bytes, native: bool) -> ctypes.Array[ctypes.c_char]:
    program = ctypes.c_void_p()
    try:
        _check_nvrtc(
            rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"batch.cu", 0, None, None), "creation"
        )
        status = rtc.nvrtcCompileProgram(program, 1, (ctypes.c_char_p * 1)(target))
        size = ctypes.c_size_t()
        if status:
            if status not in _NVRTC_SETUP_UNAVAILABLE:
                _check_nvrtc(status, "compilation")
            _check_nvrtc(rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)), "compiler log size query")
            log = ctypes.create_string_buffer(size.value)
            _check_nvrtc(rtc.nvrtcGetProgramLog(program, log), "compiler log retrieval")
            details = log.value.decode(errors="replace")
            raise _RtcSetupError(f"GPU batch compilation failed with status {status}\n{details}")
        get_size = rtc.nvrtcGetCUBINSize if native else rtc.nvrtcGetPTXSize
        get_code = rtc.nvrtcGetCUBIN if native else rtc.nvrtcGetPTX
        _check_nvrtc(get_size(program, ctypes.byref(size)), "binary size query")
        code = ctypes.create_string_buffer(size.value)
        _check_nvrtc(get_code(program, code), "binary retrieval")
    finally:
        if program.value:
            rtc.nvrtcDestroyProgram(ctypes.byref(program))
    return code


def load_kernels(source: str, runtime: _Runtime, names: tuple[bytes, ...]) -> Kernels:
    """Compile once and retrieve every entry point in the current device context."""
    rtc, driver, target, native = runtime
    code = _compile(source, rtc, target, native)
    module = ctypes.c_void_p()
    try:
        _check_cuda_setup(driver.cuModuleLoadData(ctypes.byref(module), code), "module load")
        functions = tuple(ctypes.c_void_p() for _ in names)
        for name, function in zip(names, functions, strict=True):
            _check_cuda_setup(driver.cuModuleGetFunction(ctypes.byref(function), module, name), "kernel lookup")
        return Kernels(functions, driver.cuLaunchKernel)
    except BaseException:
        if module.value:
            unload = driver.hipModuleUnload if torch.version.hip else driver.cuModuleUnload
            unload(module)
        raise


def _kernel(source: str, device: torch.device, runtime: _Runtime) -> Kernels:
    key = (source, device)
    if key not in _KERNELS:
        # ctypes releases the GIL. Recheck while holding the lock before loading a module.
        with _COMPILE_LOCK:
            if key not in _KERNELS:
                _KERNELS[key] = load_kernels(source, runtime, (b"flip_pairs",))
    return _KERNELS[key]


def launch_flip(
    source: str,
    values: torch.Tensor,
    selected: torch.Tensor,
    layout: ctypes.Structure,
    grid: tuple[int, int, int],
    runtime: _Runtime,
) -> None:
    """Compile and launch on the current stream for the raster's device."""
    device_index = values.get_device()
    with torch.cuda.device(device_index):
        (function,), launch = _kernel(source, values.device, runtime)
        pixels = ctypes.c_void_p(values.data_ptr())
        flags = ctypes.c_void_p(selected.data_ptr())
        args = (ctypes.c_void_p * 3)(ctypes.addressof(pixels), ctypes.addressof(flags), ctypes.addressof(layout))
        stream = ctypes.c_void_p(torch.cuda.current_stream(device_index).cuda_stream)
        try:
            _check_launch(launch(function, *grid, THREADS_PER_BLOCK, 1, 1, 0, stream, args, None), "kernel launch")
        finally:
            # A launch can fail after submitting writes that PyTorch's in-place tracking cannot see.
            torch.autograd.graph.increment_version(values)
