"""Build per-image uint8 gamma LUTs and map pixels via PyTorch's bundled NVRTC compiler."""

from __future__ import annotations

import ctypes
import logging
import sys
from dataclasses import dataclass
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

_THREADS_PER_BLOCK = 256
_PIXELS_PER_THREAD = 16
_PIXELS_PER_BLOCK = _THREADS_PER_BLOCK * _PIXELS_PER_THREAD
_MAX_GRID_X = 2**31 - 1
_COMPILE_LOCK = Lock()
_LOGGER = logging.getLogger(__name__)

# Status codes from CUDA 13.2 nvrtc.h and cuda.h.
_NVRTC_OUT_OF_MEMORY = 1
_NVRTC_SETUP_UNAVAILABLE = frozenset({2, 3, 5, 6, 7, 11})
_CUDA_OUT_OF_MEMORY = 2
_CUDA_SETUP_UNAVAILABLE = frozenset({3, 4, 34, 36, 100, 101, 200, 209, 218, 221, 222, 223, 302, 303, 500, 804})
# Win32 LoadLibraryExW error codes for missing, inaccessible, or incompatible DLLs
# (explicitly excluding OOM codes: 8 ERROR_NOT_ENOUGH_MEMORY, 14 ERROR_OUTOFMEMORY,
# and 1455 ERROR_COMMITMENT_LIMIT).
_WINDOWS_UNAVAILABLE_DLL_ERRORS = frozenset({2, 3, 5, 11, 123, 126, 127, 193, 1114})
_POSIX_LOADER_OOM_FRAGMENTS = (
    "cannot allocate",
    "out of memory",
    "not enough memory",
    "not enough space",
    "memory allocation failed",
)
_POSIX_UNAVAILABLE_LIBRARY_FRAGMENTS = (
    "cannot open shared object file",
    "no such file",
    "permission denied",
    "not a directory",
    "image not found",
    "library not loaded",
    "no suitable image found",
    "incompatible architecture",
    "wrong elf class",
    "invalid elf header",
    "file too short",
    "undefined symbol",
    "symbol not found",
    "version `",
    "error loading shared library",
)

_SOURCE = """
extern "C" __global__ void build_gamma_tables(
    const float* __restrict__ exponents,
    unsigned char* __restrict__ tables,
    unsigned int batch_size,
    int negative_pixels
) {
    unsigned int row = blockIdx.x;
    unsigned int code = threadIdx.x;
    if (row >= batch_size || code >= 256U) return;
    double exponent = (double)exponents[row];
    unsigned int logical = negative_pixels ? ((-code) & 255U) : code;
    unsigned int mapped = logical;
    if (exponent != 1.0) {
        double scaled = pow((double)logical / 255.0, exponent) * 255.0;
        mapped = (unsigned int)(int)scaled;
    }
    tables[(unsigned long long)row * 256ULL + (unsigned long long)code] = (unsigned char)mapped;
}

extern "C" __global__ void map_gamma_lut(
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ tables,
    unsigned char* __restrict__ output,
    unsigned long long sample_size,
    unsigned long long blocks_per_image
) {
    unsigned long long block = (unsigned long long)blockIdx.x;
    unsigned long long row = block / blocks_per_image;
    unsigned long long block_offset = (block % blocks_per_image) * 4096ULL;
    const unsigned char* __restrict__ lut = tables + row * 256ULL;
    const unsigned char* src = values + row * sample_size;
    unsigned char* dst = output + row * sample_size;
    bool aligned4 = ((((unsigned long long)src | (unsigned long long)dst) & 3ULL) == 0ULL);
    if (aligned4 && block_offset + 4096ULL <= sample_size) {
        const unsigned int* src4 = (const unsigned int*)(src + block_offset);
        unsigned int* dst4 = (unsigned int*)(dst + block_offset);
        #pragma unroll
        for (unsigned int step = 0; step < 4U; ++step) {
            unsigned int idx4 = step * 256U + threadIdx.x;
            unsigned int packed = src4[idx4];
            unsigned int mapped = (unsigned int)lut[packed & 255U]
                | ((unsigned int)lut[(packed >> 8) & 255U] << 8)
                | ((unsigned int)lut[(packed >> 16) & 255U] << 16)
                | ((unsigned int)lut[(packed >> 24) & 255U] << 24);
            dst4[idx4] = mapped;
        }
    } else {
        #pragma unroll
        for (unsigned int step = 0; step < 16U; ++step) {
            unsigned long long index =
                block_offset + (unsigned long long)step * 256ULL + (unsigned long long)threadIdx.x;
            if (index < sample_size) {
                dst[index] = lut[src[index]];
            }
        }
    }
}
"""


@dataclass(frozen=True, slots=True)
class _NvrtcApi:
    create_program: Callable[..., int]
    compile_program: Callable[..., int]
    get_program_log_size: Callable[..., int]
    get_program_log: Callable[..., int]
    get_binary_size: Callable[..., int]
    get_binary: Callable[..., int]
    destroy_program: Callable[..., int]


@dataclass(frozen=True, slots=True)
class _DriverApi:
    module_load_data: Callable[..., int]
    module_get_function: Callable[..., int]
    module_unload: Callable[..., int]
    launch_kernel: Callable[..., int]


@dataclass(frozen=True, slots=True)
class _Runtime:
    rtc: _NvrtcApi
    driver: _DriverApi
    target: bytes


_Kernels = tuple["Callable[..., int]", ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_KERNELS: dict[torch.device, _Kernels | None] = {}


class _RtcSetupError(RuntimeError):
    """Recoverable NVRTC or CUDA driver setup, compilation, or module-loading failure."""


def _check_nvrtc(status: int, operation: str) -> None:
    if not status:
        return
    if status == _NVRTC_OUT_OF_MEMORY:
        raise MemoryError(f"GPU gamma {operation} failed with NVRTC out-of-memory status {status}")
    if status in _NVRTC_SETUP_UNAVAILABLE:
        raise _RtcSetupError(f"GPU gamma {operation} failed with NVRTC status {status}")
    raise RuntimeError(f"GPU gamma {operation} failed with NVRTC status {status}")


def _check_cuda_setup(status: int, operation: str) -> None:
    if not status:
        return
    if status == _CUDA_OUT_OF_MEMORY:
        raise torch.cuda.OutOfMemoryError(f"GPU gamma {operation} failed with CUDA out-of-memory status {status}")
    if status in _CUDA_SETUP_UNAVAILABLE:
        raise _RtcSetupError(f"GPU gamma {operation} failed with CUDA status {status}")
    raise RuntimeError(f"GPU gamma {operation} failed with CUDA status {status}")


def _check_cuda_launch(status: int, operation: str) -> None:
    if not status:
        return
    if status == _CUDA_OUT_OF_MEMORY:
        raise torch.cuda.OutOfMemoryError(f"GPU gamma {operation} failed with CUDA out-of-memory status {status}")
    raise RuntimeError(f"GPU gamma {operation} failed with status {status}")


def _is_ctypes_traceback(error: BaseException, *, allow_empty: bool) -> bool:
    tb = error.__traceback__
    if tb is not None:
        tb = tb.tb_next
    if tb is None:
        return allow_empty
    ctypes_globals = ctypes.__dict__
    while tb is not None:
        if tb.tb_frame.f_globals is not ctypes_globals:
            return False
        tb = tb.tb_next
    return True


def _is_windows_unavailable_library_error(error: OSError) -> bool:
    winerror = getattr(error, "winerror", None)
    if winerror is not None:
        return winerror in _WINDOWS_UNAVAILABLE_DLL_ERRORS
    return isinstance(error, (FileNotFoundError, PermissionError))


def _is_posix_unavailable_library_error(error: OSError) -> bool:
    if type(error) is not OSError or error.errno is not None:
        return False
    message = str(error).lower()
    if any(fragment in message for fragment in _POSIX_LOADER_OOM_FRAGMENTS):
        return False
    return any(fragment in message for fragment in _POSIX_UNAVAILABLE_LIBRARY_FRAGMENTS)


def _is_missing_library_error(error: OSError) -> bool:
    if sys.platform == "win32":
        if not _is_windows_unavailable_library_error(error):
            return False
    elif not _is_posix_unavailable_library_error(error):
        return False
    return _is_ctypes_traceback(error, allow_empty=False)


def _is_missing_symbol_error(error: AttributeError, name: str) -> bool:
    if type(error) is not AttributeError or name not in str(error):
        return False
    return _is_ctypes_traceback(error, allow_empty=True)


def _resolve_symbol(library: Any, name: str) -> Callable[..., int]:
    try:
        symbol: Callable[..., int] = getattr(library, name)
    except AttributeError as error:
        if not _is_missing_symbol_error(error, name):
            raise
        raise _RtcSetupError(str(error)) from None
    return symbol


def _nvrtc_library_names() -> tuple[str, ...]:
    if torch.version.cuda is None:
        return ()
    major = int(torch.version.cuda.split(".", maxsplit=1)[0])
    if sys.platform == "win32":
        return (f"nvrtc64_{major}0_0.dll",)
    return (f"libnvrtc.so.{major}", "libnvrtc.so")


def _driver_library_names() -> tuple[str, ...]:
    return ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1",)


def _open_library(names: tuple[str, ...], description: str) -> ctypes.CDLL:
    if not names:
        raise _RtcSetupError(f"No {description} library names configured")
    last_error = ""
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError as error:
            if not _is_missing_library_error(error):
                raise
            last_error = str(error)
    raise _RtcSetupError(f"Could not load {description}: {last_error}") from None


def _load_libraries() -> tuple[Any, Any]:
    return (
        _open_library(_nvrtc_library_names(), "NVRTC"),
        _open_library(_driver_library_names(), "CUDA driver"),
    )


def _target(rtc_lib: Any, device: torch.device) -> tuple[bytes, bool]:
    """Return the compiler target flag and whether to extract a native CUBIN."""
    get_num_archs = _resolve_symbol(rtc_lib, "nvrtcGetNumSupportedArchs")
    get_archs = _resolve_symbol(rtc_lib, "nvrtcGetSupportedArchs")
    props = torch.cuda.get_device_properties(device)
    arch = f"{props.major}{props.minor}"
    count = ctypes.c_int()
    _check_nvrtc(get_num_archs(ctypes.byref(count)), "compiler architecture query")
    if count.value <= 0:
        raise _RtcSetupError("NVRTC reported no supported GPU architectures")
    supported = (ctypes.c_int * count.value)()
    _check_nvrtc(get_archs(supported), "compiler architecture query")
    capability = int(arch)
    if capability in supported:
        return f"--gpu-architecture=sm_{arch}".encode(), True
    # A newer GPU can JIT PTX from the latest compatible architecture known to this NVRTC.
    virtual = max((item for item in supported if item <= capability), default=0)
    if not virtual:
        raise _RtcSetupError(f"NVRTC cannot target the GPU's compute capability {arch}")
    return f"--gpu-architecture=compute_{virtual}".encode(), False


def _load_nvrtc_api(rtc_lib: Any, native: bool) -> _NvrtcApi:
    return _NvrtcApi(
        create_program=_resolve_symbol(rtc_lib, "nvrtcCreateProgram"),
        compile_program=_resolve_symbol(rtc_lib, "nvrtcCompileProgram"),
        get_program_log_size=_resolve_symbol(rtc_lib, "nvrtcGetProgramLogSize"),
        get_program_log=_resolve_symbol(rtc_lib, "nvrtcGetProgramLog"),
        get_binary_size=_resolve_symbol(rtc_lib, "nvrtcGetCUBINSize" if native else "nvrtcGetPTXSize"),
        get_binary=_resolve_symbol(rtc_lib, "nvrtcGetCUBIN" if native else "nvrtcGetPTX"),
        destroy_program=_resolve_symbol(rtc_lib, "nvrtcDestroyProgram"),
    )


def _load_driver_api(driver_lib: Any) -> _DriverApi:
    return _DriverApi(
        module_load_data=_resolve_symbol(driver_lib, "cuModuleLoadData"),
        module_get_function=_resolve_symbol(driver_lib, "cuModuleGetFunction"),
        module_unload=_resolve_symbol(driver_lib, "cuModuleUnload"),
        launch_kernel=_resolve_symbol(driver_lib, "cuLaunchKernel"),
    )


@cache
def get_runtime(device: torch.device) -> _Runtime | None:
    """Resolve bundled NVRTC and CUDA driver symbols for `device`, or return None if unavailable."""
    if torch.version.cuda is None:
        return None
    reason: str
    try:
        rtc_lib, driver_lib = _load_libraries()
        target, native = _target(rtc_lib, device)
        rtc_api = _load_nvrtc_api(rtc_lib, native)
        driver_api = _load_driver_api(driver_lib)
    except _RtcSetupError as error:
        reason = str(error)
    else:
        return _Runtime(rtc_api, driver_api, target)
    _LOGGER.warning(
        "Batch Gamma is using PyTorch on %s because the GPU runtime compiler is unavailable: %s",
        str(device),
        reason,
    )
    return None


def _handle_cleanup_error(primary: BaseException, cleanup_error: BaseException) -> None:
    if isinstance(primary, _RtcSetupError):
        raise cleanup_error from primary
    primary.add_note(f"Cleanup also failed: {cleanup_error}")


def _check_destroy_status(status: int) -> None:
    if not status:
        return
    if status == _NVRTC_OUT_OF_MEMORY:
        raise MemoryError(f"GPU gamma program destroy failed with NVRTC out-of-memory status {status}")
    raise RuntimeError(f"GPU gamma program destroy failed with NVRTC status {status}")


def _check_unload_status(status: int) -> None:
    _check_cuda_launch(status, "module unload")


class _OwnedHandle:
    """Single-attempt owner for a native NVRTC program or CUDA module handle."""

    __slots__ = ("_byref", "_pending", "handle")

    def __init__(self, release_fn: Callable[..., int], *, byref: bool) -> None:
        self._pending: list[Callable[..., int]] = [release_fn]
        self._byref = byref
        self.handle = ctypes.c_void_p()

    def release_once(self) -> int:
        if not self.handle.value or not self._pending:
            return 0
        # Pop and invoke on one line so a trace line event cannot split claiming from freeing.
        return self._pending.pop()(ctypes.byref(self.handle) if self._byref else self.handle)

    def release_on_error(self, check_status: Callable[[int], None], primary: BaseException) -> None:
        if not self.handle.value or not self._pending:
            return
        try:
            check_status(self._pending.pop()(ctypes.byref(self.handle) if self._byref else self.handle))
        except BaseException as cleanup_error:  # noqa: BLE001
            _handle_cleanup_error(primary, cleanup_error)


def _raise_compilation_error(rtc: _NvrtcApi, program: ctypes.c_void_p, status: int) -> None:
    if status not in _NVRTC_SETUP_UNAVAILABLE:
        _check_nvrtc(status, "compilation")
    size = ctypes.c_size_t()
    _check_nvrtc(rtc.get_program_log_size(program, ctypes.byref(size)), "compiler log size query")
    log = ctypes.create_string_buffer(size.value)
    _check_nvrtc(rtc.get_program_log(program, log), "compiler log retrieval")
    details = log.value.decode(errors="replace")
    raise _RtcSetupError(f"GPU gamma compilation failed with status {status}\n{details}")


def _compile(source: str, rtc: _NvrtcApi, target: bytes) -> ctypes.Array[ctypes.c_char]:
    owned = _OwnedHandle(rtc.destroy_program, byref=True)
    program = owned.handle
    try:
        try:
            _check_nvrtc(
                rtc.create_program(ctypes.byref(program), source.encode(), b"gamma_lut.cu", 0, None, None),
                "creation",
            )
            status = rtc.compile_program(program, 1, (ctypes.c_char_p * 1)(target))
            if status:
                _raise_compilation_error(rtc, program, status)
            size = ctypes.c_size_t()
            _check_nvrtc(rtc.get_binary_size(program, ctypes.byref(size)), "binary size query")
            code = ctypes.create_string_buffer(size.value)
            _check_nvrtc(rtc.get_binary(program, code), "binary retrieval")
            destroy_status = owned.release_once()
        except BaseException as primary:
            owned.release_on_error(_check_destroy_status, primary)
            raise
    except BaseException as secondary:
        owned.release_on_error(_check_destroy_status, secondary)
        raise
    _check_destroy_status(destroy_status)
    return code


def _load_into_cache(device: torch.device, runtime: _Runtime) -> _Kernels:
    code = _compile(_SOURCE, runtime.rtc, runtime.target)
    driver = runtime.driver
    owned = _OwnedHandle(driver.module_unload, byref=False)
    module = owned.handle
    published: _Kernels | None = None
    try:
        try:
            _check_cuda_setup(driver.module_load_data(ctypes.byref(module), code), "module load")
            build_fn = ctypes.c_void_p()
            _check_cuda_setup(
                driver.module_get_function(ctypes.byref(build_fn), module, b"build_gamma_tables"),
                "build kernel lookup",
            )
            map_fn = ctypes.c_void_p()
            _check_cuda_setup(
                driver.module_get_function(ctypes.byref(map_fn), module, b"map_gamma_lut"),
                "map kernel lookup",
            )
            # Keep the module handle referenced for the lifetime of the cached kernel functions.
            kernels: _Kernels = (driver.launch_kernel, module, build_fn, map_fn)
            published = kernels
            _KERNELS[device] = kernels
        except BaseException as primary:
            if published is None or dict.get(_KERNELS, device) is not published:
                owned.release_on_error(_check_unload_status, primary)
            raise
    except BaseException as secondary:
        if published is None or dict.get(_KERNELS, device) is not published:
            owned.release_on_error(_check_unload_status, secondary)
        raise
    return kernels


def _get_kernels(device: torch.device, runtime: _Runtime) -> _Kernels | None:
    if device in _KERNELS:
        return _KERNELS[device]
    # ctypes releases the GIL; recheck inside the lock before compiling and loading a module.
    failure_reason: str | None = None
    with _COMPILE_LOCK:
        if device not in _KERNELS:
            try:
                with torch.cuda.device(device):
                    kernels: _Kernels | None = _load_into_cache(device, runtime)
            except _RtcSetupError as error:
                failure_reason = str(error)
                _KERNELS[device] = None
                kernels = None
        else:
            kernels = _KERNELS[device]
    if failure_reason is not None:
        _LOGGER.warning(
            "Batch Gamma is using PyTorch on %s because kernel compilation failed: %s",
            str(device),
            failure_reason,
        )
    return kernels


def _launch_build(
    launch: Callable[..., int],
    function: ctypes.c_void_p,
    exponents: Tensor,
    tables: Tensor,
    batch_size: int,
    negative_pixels: bool,
    stream: ctypes.c_void_p,
) -> None:
    exponents_ptr = ctypes.c_void_p(exponents.data_ptr())
    tables_ptr = ctypes.c_void_p(tables.data_ptr())
    count_arg = ctypes.c_uint32(batch_size)
    neg_arg = ctypes.c_int32(int(negative_pixels))
    args = (ctypes.c_void_p * 4)(
        ctypes.addressof(exponents_ptr),
        ctypes.addressof(tables_ptr),
        ctypes.addressof(count_arg),
        ctypes.addressof(neg_arg),
    )
    status = launch(function, batch_size, 1, 1, _THREADS_PER_BLOCK, 1, 1, 0, stream, args, None)
    _check_cuda_launch(status, "build kernel launch")


def _launch_map(
    launch: Callable[..., int],
    function: ctypes.c_void_p,
    values: Tensor,
    tables: Tensor,
    output: Tensor,
    sample_size: int,
    blocks_per_image: int,
    total_blocks: int,
    stream: ctypes.c_void_p,
) -> None:
    values_ptr = ctypes.c_void_p(values.data_ptr())
    tables_ptr = ctypes.c_void_p(tables.data_ptr())
    output_ptr = ctypes.c_void_p(output.data_ptr())
    sample_arg = ctypes.c_uint64(sample_size)
    blocks_arg = ctypes.c_uint64(blocks_per_image)
    args = (ctypes.c_void_p * 5)(
        ctypes.addressof(values_ptr),
        ctypes.addressof(tables_ptr),
        ctypes.addressof(output_ptr),
        ctypes.addressof(sample_arg),
        ctypes.addressof(blocks_arg),
    )
    status = launch(function, total_blocks, 1, 1, _THREADS_PER_BLOCK, 1, 1, 0, stream, args, None)
    _check_cuda_launch(status, "map kernel launch")


def apply_tables(values: Tensor, exponents: Tensor) -> Tensor | None:
    """Apply a 256-byte LUT per image on CUDA, or return None when NVRTC compilation is unavailable."""
    batch_size = len(values)
    sample_size = values.numel() // batch_size
    blocks_per_image = (sample_size + _PIXELS_PER_BLOCK - 1) // _PIXELS_PER_BLOCK
    total_blocks = blocks_per_image * batch_size
    if batch_size > _MAX_GRID_X or total_blocks > _MAX_GRID_X:
        return None
    device = values.device
    runtime = get_runtime(device)
    if runtime is None:
        return None
    kernels = _get_kernels(device, runtime)
    if kernels is None:
        return None
    launch, _module, build_fn, map_fn = kernels
    # A contiguous view can still carry a lazy negative bit that raw pointer loads cannot see.
    if exponents.is_neg():
        exponents = exponents.resolve_neg()
    exponents_dense = exponents.contiguous()
    tables = torch.empty((batch_size, 256), dtype=torch.uint8, device=device)
    output = torch.empty_like(values)
    with torch.cuda.device(device):
        stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _launch_build(launch, build_fn, exponents_dense, tables, batch_size, values.is_neg(), stream)
        _launch_map(launch, map_fn, values, tables, output, sample_size, blocks_per_image, total_blocks, stream)
    return output
