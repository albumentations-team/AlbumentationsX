"""Compile the header-free flip kernel with the runtime compiler shipped with PyTorch."""

import ctypes
import logging
from collections.abc import Callable
from functools import cache
from threading import Lock

import torch
from torch.cuda import _utils as cuda_utils

_COMPILE_LOCK = Lock()
_Kernel = tuple[Callable[..., int], ctypes.c_void_p]
_KERNELS: dict[tuple[str, torch.device], _Kernel | None] = {}
_LOGGER = logging.getLogger(__name__)


@cache
def device_info(device: torch.device) -> tuple[str, int]:
    try:
        props = torch.cuda.get_device_properties(device)
        arch = props.gcnArchName if torch.version.hip else f"{props.major}{props.minor}"
        return arch, getattr(props, "L2_cache_size", 0)
    except (AttributeError, OSError, RuntimeError, ValueError):
        # NVRTC can emit portable PTX without a device query. Disable cache-size tuning in this case.
        return "", 0


def _check(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"GPU flip {operation} failed with status {status}")


def _target(rtc: ctypes.CDLL, device: torch.device) -> tuple[bytes, bool]:
    """Return the compiler target and whether to extract a native binary."""
    arch, _ = device_info(device)
    if torch.version.hip:
        if not arch:
            raise RuntimeError("HIPRTC requires a target architecture")
        return f"--offload-arch={arch}".encode(), True

    count = ctypes.c_int()
    _check(rtc.nvrtcGetNumSupportedArchs(ctypes.byref(count)), "compiler architecture query")
    supported = (ctypes.c_int * count.value)()
    _check(rtc.nvrtcGetSupportedArchs(supported), "compiler architecture query")
    if not arch:
        return f"--gpu-architecture=compute_{min(supported)}".encode(), False
    capability = int(arch)
    if capability in supported:
        return f"--gpu-architecture=sm_{arch}".encode(), True
    # A newer GPU can JIT PTX from the latest compatible architecture known to this NVRTC.
    virtual = max((arch for arch in supported if arch <= capability), default=0)
    if not virtual:
        raise RuntimeError(f"NVRTC cannot target the GPU's compute capability {arch}")
    return f"--gpu-architecture=compute_{virtual}".encode(), False


@cache
def _runtime(device: torch.device) -> tuple[ctypes.CDLL, ctypes.CDLL, bytes, bool] | None:
    try:
        rtc = cuda_utils._get_gpu_rtc_library()  # noqa: SLF001
        driver = cuda_utils._get_gpu_runtime_library()  # noqa: SLF001
        target, native = _target(rtc, device)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
        _LOGGER.warning(
            "Batch Flip is using PyTorch on %s because the GPU runtime compiler is unavailable: %s", device, error
        )
        return None
    return rtc, driver, target, native


def _compile(source: str, rtc: ctypes.CDLL, target: bytes, native: bool) -> ctypes.Array[ctypes.c_char]:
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


def _load_kernel(source: str, device: torch.device) -> _Kernel | None:
    runtime = _runtime(device)
    if runtime is None:
        return None
    rtc, driver, target, native = runtime
    code = _compile(source, rtc, target, native)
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


def _kernel(source: str, device: torch.device) -> _Kernel | None:
    key = (source, device)
    if key not in _KERNELS:
        # ctypes releases the GIL. Recheck while holding the lock before loading a module.
        with _COMPILE_LOCK:
            if key not in _KERNELS:
                _KERNELS[key] = _load_kernel(source, device)
    return _KERNELS[key]


def launch_flip(
    source: str,
    values: torch.Tensor,
    selected: torch.Tensor,
    layout: ctypes.Structure,
    grid: tuple[int, int, int],
) -> bool:
    """Return False when the runtime compiler is unavailable. Propagate compilation and launch errors."""
    device_index = values.get_device()
    with torch.cuda.device(device_index):
        kernel = _kernel(source, values.device)
        if kernel is None:
            return False
        launch, function = kernel
        pixels = ctypes.c_void_p(values.data_ptr())
        flags = ctypes.c_void_p(selected.data_ptr())
        args = (ctypes.c_void_p * 3)(ctypes.addressof(pixels), ctypes.addressof(flags), ctypes.addressof(layout))
        stream = ctypes.c_void_p(torch.cuda.current_stream(device_index).cuda_stream)
        # Raw writes bypass PyTorch's in-place operators. Invalidate saved views once the kernel is ready.
        torch.autograd.graph.increment_version(values)
        _check(launch(function, *grid, 256, 1, 1, 0, stream, args, None), "kernel launch")
    return True
