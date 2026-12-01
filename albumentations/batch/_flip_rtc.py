"""Compile the header-free flip kernel with the runtime compiler shipped with PyTorch."""

import ctypes
from collections.abc import Callable
from functools import cache
from threading import Lock

import torch
from torch.cuda._utils import _get_gpu_rtc_library, _get_gpu_runtime_library

_COMPILE_LOCK = Lock()


def _check(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"GPU flip {operation} failed with status {status}")


def _target(rtc: ctypes.CDLL, device: torch.device) -> tuple[bytes, bool]:
    """Return the compiler target and whether to extract a native binary."""
    properties = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        return f"--offload-arch={properties.gcnArchName}".encode(), True

    major, minor = properties.major, properties.minor
    capability = major * 10 + minor
    count = ctypes.c_int()
    _check(rtc.nvrtcGetNumSupportedArchs(ctypes.byref(count)), "compiler architecture query")
    supported = (ctypes.c_int * count.value)()
    _check(rtc.nvrtcGetSupportedArchs(supported), "compiler architecture query")
    if capability in supported:
        return f"--gpu-architecture=sm_{capability}".encode(), True
    # A newer GPU can JIT PTX from the latest compatible architecture known to this NVRTC.
    virtual = max((arch for arch in supported if arch <= capability), default=0)
    if not virtual:
        raise RuntimeError(f"NVRTC cannot target the GPU's compute capability {major}.{minor}")
    return f"--gpu-architecture=compute_{virtual}".encode(), False


def _compile(source: str, device: torch.device) -> ctypes.Array[ctypes.c_char]:
    rtc = _get_gpu_rtc_library()
    target, native = _target(rtc, device)
    program = ctypes.c_void_p()
    _check(rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"flip_pairs.cu", 0, None, None), "creation")
    try:
        status = rtc.nvrtcCompileProgram(program, 1, (ctypes.c_char_p * 1)(target))
        size = ctypes.c_size_t()
        if status:
            _check(rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)), "compiler log size query")
            log = ctypes.create_string_buffer(size.value)
            _check(rtc.nvrtcGetProgramLog(program, log), "compiler log retrieval")
            details = log.value.decode(errors="replace")
            raise RuntimeError(f"GPU flip compilation failed with status {status}\n{details}")
        get_size = rtc.nvrtcGetCUBINSize if native else rtc.nvrtcGetPTXSize
        get_code = rtc.nvrtcGetCUBIN if native else rtc.nvrtcGetPTX
        _check(get_size(program, ctypes.byref(size)), "binary size query")
        code = ctypes.create_string_buffer(size.value)
        _check(get_code(program, code), "binary retrieval")
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))
    return code


@cache
def _kernel(source: str, device: torch.device) -> tuple[Callable[..., int], ctypes.c_void_p]:
    code = _compile(source, device)
    driver = _get_gpu_runtime_library()
    module = ctypes.c_void_p()
    _check(driver.cuModuleLoadData(ctypes.byref(module), code), "module load")
    function = ctypes.c_void_p()
    status = driver.cuModuleGetFunction(ctypes.byref(function), module, b"flip_pairs")
    if status:
        unload = driver.hipModuleUnload if torch.version.hip else driver.cuModuleUnload
        unload(module)
        _check(status, "kernel lookup")
    # The device module stays loaded for the lifetime of the cached function.
    return driver.cuLaunchKernel, function


def launch_flip(
    source: str,
    values: torch.Tensor,
    selected: torch.Tensor,
    layout: ctypes.Structure,
    grid: tuple[int, int, int],
) -> None:
    """Launch flip_pairs on the current PyTorch stream for the raster device."""
    device_index = values.get_device()
    with torch.cuda.device(device_index):
        # ctypes releases the GIL during compilation; load each device module just once.
        with _COMPILE_LOCK:
            launch, function = _kernel(source, values.device)
        pixels = ctypes.c_void_p(values.data_ptr())
        flags = ctypes.c_void_p(selected.data_ptr())
        args = (ctypes.c_void_p * 3)(ctypes.addressof(pixels), ctypes.addressof(flags), ctypes.addressof(layout))
        stream = ctypes.c_void_p(torch.cuda.current_stream(device_index).cuda_stream)
        # Raw writes bypass PyTorch's in-place operators. Invalidate saved views once the kernel is ready.
        torch.autograd.graph.increment_version(values)
        _check(launch(function, *grid, 256, 1, 1, 0, stream, args, None), "kernel launch")
