"""Launch Gamma sampling, byte lookup and half-precision power via PyTorch's bundled NVRTC."""

from __future__ import annotations

import ctypes
import logging
import sys
from dataclasses import dataclass
from functools import cache
from threading import Lock, local
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

_THREADS_PER_BLOCK = 256
_PIXELS_PER_THREAD = 16
_PIXELS_PER_BLOCK = _THREADS_PER_BLOCK * _PIXELS_PER_THREAD
_MAP_PIXELS_PER_BLOCK = _THREADS_PER_BLOCK * 64
_MAX_GRID_X = 2**31 - 1
_MAX_GRID_Y = 65535
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)  # noqa: SLF001 - optional PyTorch fast path
_CURRENT_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)  # noqa: SLF001 - avoid lazy_init
_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)  # noqa: SLF001 - vmap storage
_IS_COMPILING = torch.compiler.is_compiling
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
using Count = unsigned long long;
using Half = unsigned short;

extern "C" __global__ void select_exponents(float* exponents, const float* draws, float p, Count size) {
    Count index = Count(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size && draws[index] >= p) exponents[index] = 1.f;
}

// Convert in registers without an FP32 batch or a dependency on CUDA headers.
__device__ __forceinline__ Half power_half(Half pixel, float gamma) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(pixel));
    value = powf(value, gamma);
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(pixel) : "f"(value));
    return pixel;
}

struct __align__(16) HalfPack { Half pixels[8]; };

extern "C" __global__ void apply_half(
    const Half* values, const float* exponents, Half* output, Count sample_size
) {
    Count start = Count(blockIdx.x) * 4096;
    Count pos = Count(blockIdx.y) * sample_size + start;
    const Half* src = values + pos;
    Half* dst = output + pos;
    const float gamma = exponents[blockIdx.y];
    if (start + 4096 <= sample_size && ((Count(src) | Count(dst)) & 15) == 0) {
        #pragma unroll
        for (unsigned step = 0; step < 2; ++step) {
            unsigned index = threadIdx.x + step * 256;
            HalfPack pack = reinterpret_cast<const HalfPack*>(src)[index];
            if (gamma != 1.f) {
                #pragma unroll
                for (unsigned pixel = 0; pixel < 8; ++pixel) {
                    pack.pixels[pixel] = power_half(pack.pixels[pixel], gamma);
                }
            }
            reinterpret_cast<HalfPack*>(dst)[index] = pack;
        }
    } else {
        #pragma unroll 2
        for (unsigned step = 0; step < 16; ++step) {
            unsigned index = threadIdx.x + step * 256;
            if (start + index < sample_size) {
                dst[index] = gamma == 1.f ? src[index] : power_half(src[index], gamma);
            }
        }
    }
}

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

__device__ __forceinline__ unsigned int map_word(const unsigned char* __restrict__ lut, unsigned int word) {
    return (unsigned int)lut[word & 255U]
        | ((unsigned int)lut[(word >> 8) & 255U] << 8)
        | ((unsigned int)lut[(word >> 16) & 255U] << 16)
        | ((unsigned int)lut[(word >> 24) & 255U] << 24);
}

extern "C" __global__ void map_gamma_lut(
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ tables,
    unsigned char* __restrict__ output,
    unsigned long long sample_size,
    unsigned long long blocks_per_image
) {
    unsigned long long row;
    unsigned long long block_offset;
    if (gridDim.y > 1U) {
        row = (unsigned long long)blockIdx.y;
        block_offset = (unsigned long long)blockIdx.x * 16384ULL;
    } else if (blocks_per_image == (unsigned long long)gridDim.x) {
        row = 0ULL;
        block_offset = (unsigned long long)blockIdx.x * 16384ULL;
    } else {
        unsigned long long block = (unsigned long long)blockIdx.x;
        row = block / blocks_per_image;
        block_offset = (block % blocks_per_image) * 16384ULL;
    }
    const unsigned char* __restrict__ lut = tables + row * 256ULL;
    const unsigned char* src = values + row * sample_size + block_offset;
    unsigned char* dst = output + row * sample_size + block_offset;
    bool full_tile = (block_offset + 16384ULL <= sample_size);
    unsigned long long align_bits = (unsigned long long)src | (unsigned long long)dst;
    if (full_tile && (align_bits & 15ULL) == 0ULL) {
        const unsigned int* src4 = reinterpret_cast<const unsigned int*>(src);
        unsigned int* dst4 = reinterpret_cast<unsigned int*>(dst);
        #pragma unroll
        for (unsigned int step = 0U; step < 4U; ++step) {
            unsigned int idx = (step * 256U + threadIdx.x) * 4U;
            unsigned int w0;
            unsigned int w1;
            unsigned int w2;
            unsigned int w3;
            asm(
                "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
                : "l"(src4 + idx)
            );
            w0 = map_word(lut, w0);
            w1 = map_word(lut, w1);
            w2 = map_word(lut, w2);
            w3 = map_word(lut, w3);
            asm volatile(
                "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                :: "l"(dst4 + idx), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
            );
        }
    } else if (full_tile && (align_bits & 3ULL) == 0ULL) {
        const unsigned int* src4 = reinterpret_cast<const unsigned int*>(src);
        unsigned int* dst4 = reinterpret_cast<unsigned int*>(dst);
        #pragma unroll
        for (unsigned int step = 0U; step < 16U; ++step) {
            unsigned int idx4 = step * 256U + threadIdx.x;
            dst4[idx4] = map_word(lut, src4[idx4]);
        }
    } else {
        #pragma unroll 4
        for (unsigned int step = 0U; step < 64U; ++step) {
            unsigned long long index = (unsigned long long)step * 256ULL + (unsigned long long)threadIdx.x;
            if (block_offset + index < sample_size) {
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


class _Kernels(NamedTuple):
    launch: Callable[..., int]
    module: ctypes.c_void_p
    build: ctypes.c_void_p
    mapping: ctypes.c_void_p
    select: ctypes.c_void_p
    half: ctypes.c_void_p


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

            def lookup(name: bytes, operation: str) -> ctypes.c_void_p:
                function = ctypes.c_void_p()
                _check_cuda_setup(driver.module_get_function(ctypes.byref(function), module, name), operation)
                return function

            # Keep the module handle referenced for the lifetime of the cached kernel functions.
            kernels = _Kernels(
                driver.launch_kernel,
                module,
                lookup(b"build_gamma_tables", "build kernel lookup"),
                lookup(b"map_gamma_lut", "map kernel lookup"),
                lookup(b"select_exponents", "selection kernel lookup"),
                lookup(b"apply_half", "half kernel lookup"),
            )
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


def _get_kernels(device: torch.device) -> _Kernels | None:
    kernels = _KERNELS.get(device)
    if kernels is not None:
        return kernels
    if device in _KERNELS:
        return None
    runtime = get_runtime(device)
    if runtime is None:
        return None
    # ctypes releases the GIL; recheck inside the lock before compiling and loading a module.
    failure_reason: str | None = None
    with _COMPILE_LOCK:
        if device not in _KERNELS:
            try:
                with torch.cuda.device(device):
                    # A device guard alone can leave the default device without a current driver context.
                    torch.cuda.set_device(device)
                    kernels = _load_into_cache(device, runtime)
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


class _Arguments:
    """Live references to driver arguments. The driver copies the values during launch."""

    def __init__(self) -> None:
        self.source = ctypes.c_void_p()
        self.second = ctypes.c_void_p()
        self.output = ctypes.c_void_p()
        self.stream = ctypes.c_void_p()
        self.size = ctypes.c_uint64()
        self.blocks = ctypes.c_uint64()
        self.batch = ctypes.c_uint32()
        self.negative = ctypes.c_int32()
        self.threshold = ctypes.c_float()
        self.build = self._pointers(self.source, self.second, self.batch, self.negative)
        self.mapping = self._pointers(self.source, self.second, self.output, self.size, self.blocks)
        self.select = self._pointers(self.source, self.second, self.threshold, self.size)
        self.half = self._pointers(self.source, self.second, self.output, self.size)

    @staticmethod
    def _pointers(*scalars: Any) -> ctypes.Array[ctypes.c_void_p]:
        return (ctypes.c_void_p * len(scalars))(*(ctypes.addressof(arg) for arg in scalars))


class _LaunchState(local):
    def __init__(self) -> None:
        self.pool: list[_Arguments] = []
        self.initialized: set[int] = set()


_LOCAL = _LaunchState()


def _arguments() -> _Arguments:
    # The driver releases the GIL. A nested call in the same thread also needs a private buffer.
    pool = _LOCAL.pool
    return pool.pop() if pool else _Arguments()


def _raw_stream(index: int) -> int:
    if index not in _LOCAL.initialized:
        # A worker can receive CUDA tensors and already compiled kernels from another thread.
        torch.cuda.set_device(index)
        _LOCAL.initialized.add(index)
    stream: int = _RAW_STREAM(index) if _RAW_STREAM is not None else torch.cuda.current_stream(index).cuda_stream
    return stream


def _stream_handle(args: _Arguments, stream: int | ctypes.c_void_p) -> ctypes.c_void_p:
    if isinstance(stream, int):
        args.stream.value = stream
        return args.stream
    return stream


def _launch_build(
    launch: Callable[..., int],
    function: ctypes.c_void_p,
    exponents: Tensor,
    tables: Tensor,
    batch_size: int,
    negative_pixels: bool,
    stream: int | ctypes.c_void_p,
) -> None:
    args = _arguments()
    try:
        args.source.value = exponents.data_ptr()
        args.second.value = tables.data_ptr()
        args.batch.value = batch_size
        args.negative.value = negative_pixels
        status = launch(
            function, batch_size, 1, 1, _THREADS_PER_BLOCK, 1, 1, 0, _stream_handle(args, stream), args.build, None
        )
        _check_cuda_launch(status, "build kernel launch")
    finally:
        _LOCAL.pool.append(args)


def _launch_map(
    launch: Callable[..., int],
    function: ctypes.c_void_p,
    values: Tensor,
    tables: Tensor,
    output: Tensor,
    sample_size: int,
    blocks_per_image: int,
    total_blocks: int,
    stream: int | ctypes.c_void_p,
    grid_y: int = 1,
) -> None:
    args = _arguments()
    try:
        args.source.value = values.data_ptr()
        args.second.value = tables.data_ptr()
        args.output.value = output.data_ptr()
        args.size.value = sample_size
        args.blocks.value = blocks_per_image
        status = launch(
            function,
            total_blocks,
            grid_y,
            1,
            _THREADS_PER_BLOCK,
            1,
            1,
            0,
            _stream_handle(args, stream),
            args.mapping,
            None,
        )
        _check_cuda_launch(status, "map kernel launch")
    finally:
        _LOCAL.pool.append(args)


def _launch_select(
    launch: Callable[..., int],
    function: ctypes.c_void_p,
    exponents: Tensor,
    draws: Tensor,
    threshold: float,
    blocks: int,
    stream: int | ctypes.c_void_p,
    size: int | None = None,
) -> None:
    args = _arguments()
    try:
        args.source.value = exponents.data_ptr()
        args.second.value = draws.data_ptr()
        args.threshold.value = threshold
        args.size.value = exponents.numel() if size is None else size
        status = launch(
            function, blocks, 1, 1, _THREADS_PER_BLOCK, 1, 1, 0, _stream_handle(args, stream), args.select, None
        )
        _check_cuda_launch(status, "selection kernel launch")
    finally:
        _LOCAL.pool.append(args)


def _launch_half(
    launch: Callable[..., int],
    function: ctypes.c_void_p,
    values: Tensor,
    exponents: Tensor,
    output: Tensor,
    blocks: int,
    stream: int | ctypes.c_void_p,
    batch: int | None = None,
    sample_size: int | None = None,
) -> None:
    args = _arguments()
    try:
        grid_y = values.size(0) if batch is None else batch
        args.source.value = values.data_ptr()
        args.second.value = exponents.data_ptr()
        args.output.value = output.data_ptr()
        args.size.value = values.numel() // grid_y if sample_size is None else sample_size
        status = launch(
            function, blocks, grid_y, 1, _THREADS_PER_BLOCK, 1, 1, 0, _stream_handle(args, stream), args.half, None
        )
        _check_cuda_launch(status, "half kernel launch")
    finally:
        _LOCAL.pool.append(args)


def _can_launch(first: Tensor, second: Tensor) -> bool:
    return (
        type(first) is torch.Tensor
        and type(second) is torch.Tensor
        and not _IS_COMPILING()
        and _TRANSFORMS_ACTIVE is not None
        and not _TRANSFORMS_ACTIVE()
    )


def _run_tables(
    kernels: _Kernels,
    values: Tensor,
    exponents: Tensor,
    tables: Tensor,
    output: Tensor,
    batch_size: int,
    sample_size: int,
    blocks_per_image: int,
    grid_x: int,
    grid_y: int,
    index: int,
) -> None:
    stream = _raw_stream(index)
    _launch_build(kernels.launch, kernels.build, exponents, tables, batch_size, values.is_neg(), stream)
    _launch_map(
        kernels.launch,
        kernels.mapping,
        values,
        tables,
        output,
        sample_size,
        blocks_per_image,
        grid_x,
        stream,
        grid_y,
    )


def select_exponents(
    exponents: Tensor,
    draws: Tensor,
    threshold: float,
    *,
    device: torch.device | None = None,
    index: int | None = None,
) -> bool:
    """Set skipped entries of a fresh plan to one without materializing a boolean mask."""
    size = exponents.numel()
    blocks = (size + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
    if blocks > _MAX_GRID_X or not _can_launch(exponents, draws):
        return False
    if device is None:
        device = exponents.device
    kernels = _get_kernels(device)
    if kernels is None:
        return False
    dev_index = exponents.get_device() if index is None else index
    if dev_index in _LOCAL.initialized and _CURRENT_DEVICE() == dev_index:
        _launch_select(
            kernels.launch, kernels.select, exponents, draws, threshold, blocks, _raw_stream(dev_index), size
        )
    else:
        with torch.cuda.device(dev_index):
            _launch_select(
                kernels.launch, kernels.select, exponents, draws, threshold, blocks, _raw_stream(dev_index), size
            )
    return True


def apply_half(
    values: Tensor,
    exponents: Tensor,
    *,
    device: torch.device | None = None,
    index: int | None = None,
    elements: int | None = None,
) -> Tensor | None:
    """Apply a power per contiguous CUDA half sample, or defer unsupported launches to PyTorch."""
    batch = values.size(0)
    sample_size = (values.numel() if elements is None else elements) // batch
    blocks = (sample_size + _PIXELS_PER_BLOCK - 1) // _PIXELS_PER_BLOCK
    if batch > _MAX_GRID_Y or blocks > _MAX_GRID_X or not _can_launch(values, exponents):
        return None
    if device is None:
        device = values.device
    kernels = _get_kernels(device)
    if kernels is None:
        return None
    dev_index = values.get_device() if index is None else index
    if dev_index in _LOCAL.initialized and _CURRENT_DEVICE() == dev_index:
        output = torch.empty_like(values)
        _launch_half(
            kernels.launch, kernels.half, values, exponents, output, blocks, _raw_stream(dev_index), batch, sample_size
        )
    else:
        with torch.cuda.device(dev_index):
            output = torch.empty_like(values)
            _launch_half(
                kernels.launch,
                kernels.half,
                values,
                exponents,
                output,
                blocks,
                _raw_stream(dev_index),
                batch,
                sample_size,
            )
    return output


def apply_tables(
    values: Tensor,
    exponents: Tensor,
    *,
    device: torch.device | None = None,
    index: int | None = None,
) -> Tensor | None:
    """Apply a 256-byte LUT per image on CUDA, or return None when NVRTC compilation is unavailable."""
    batch_size = values.size(0)
    sample_size = values.numel() // batch_size
    blocks_per_image = (sample_size + _MAP_PIXELS_PER_BLOCK - 1) // _MAP_PIXELS_PER_BLOCK
    if batch_size <= _MAX_GRID_Y:
        if blocks_per_image > _MAX_GRID_X:
            return None
        grid_x, grid_y = blocks_per_image, batch_size
    else:
        total_blocks = blocks_per_image * batch_size
        if batch_size > _MAX_GRID_X or total_blocks > _MAX_GRID_X:
            return None
        grid_x, grid_y = total_blocks, 1
    if device is None:
        device = values.device
    kernels = _get_kernels(device)
    if kernels is None:
        return None
    # A contiguous view can still carry a lazy negative bit that raw pointer loads cannot see.
    if exponents.is_neg():
        exponents = exponents.resolve_neg()
    if not exponents.is_contiguous():
        exponents = exponents.contiguous()
    tables = torch.empty((batch_size, 256), dtype=torch.uint8, device=device)
    output = torch.empty_like(values)
    dev_index = values.get_device() if index is None else index
    if dev_index in _LOCAL.initialized and _CURRENT_DEVICE() == dev_index:
        _run_tables(
            kernels,
            values,
            exponents,
            tables,
            output,
            batch_size,
            sample_size,
            blocks_per_image,
            grid_x,
            grid_y,
            dev_index,
        )
    else:
        with torch.cuda.device(dev_index):
            _run_tables(
                kernels,
                values,
                exponents,
                tables,
                output,
                batch_size,
                sample_size,
                blocks_per_image,
                grid_x,
                grid_y,
                dev_index,
            )
    return output
