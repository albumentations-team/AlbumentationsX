"""Optional single-pass byte transforms sharing one CUDA module per device."""

from __future__ import annotations

import ctypes
import errno
import logging
import math
import sys
from contextlib import contextmanager
from functools import lru_cache
from importlib import import_module
from importlib.machinery import PathFinder
from pathlib import Path
from struct import Struct
from threading import Lock, local
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import FrameType, ModuleType

# CPU builds and some PyTorch releases omit these fast paths.
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)  # noqa: SLF001
_current_device = getattr(torch._C, "_cuda_getDevice", None)  # noqa: SLF001
_transforms_active = getattr(torch._C, "_are_functorch_transforms_active", None)  # noqa: SLF001
_is_tracing = getattr(torch._C, "_is_tracing", None)  # noqa: SLF001
_function_mode_enabled = getattr(torch._C, "_is_torch_function_mode_enabled", None)  # noqa: SLF001
_dispatch_depth = getattr(torch._C, "_len_torch_dispatch_stack", None)  # noqa: SLF001
_included = getattr(torch._C, "_dispatch_tls_is_dispatch_key_included", None)  # noqa: SLF001
_pre_dispatch = getattr(getattr(torch._C, "DispatchKey", None), "PreDispatch", None)  # noqa: SLF001
_philox_state = getattr(torch.Generator, "philox_state", None)
_SOLARIZE, _POSTERIZE, _INVERT, _SAMPLE, _THRESHOLDS, _INVERT_DRAW, _POSTERIZE_DRAW = range(7)
_NAMES = (b"solarize", b"posterize", b"invert", b"sample_masks", b"thresholds", b"invert_draw", b"posterize_draw")
_POSTERIZE_DRAW_TYPES = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_ulonglong,
    ctypes.c_float,
    ctypes.c_ulonglong,
    ctypes.c_ulonglong,
    ctypes.c_uint,
)
_INVERT_VALUES = Struct("@QQQf4xQQ")
_THRESHOLD_TYPES = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_double)
_PACKED_RANGES = 8
_U64 = (1 << 64) - 1
_SAMPLE_TYPES = (
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_ulonglong,
    ctypes.c_float,
    ctypes.c_ulonglong,
    ctypes.c_ulonglong,
)
_THREADS = 256
_LAST_UNIT = math.nextafter(1.0, 0.0)
_BLOCK_BYTES = 4096
_MAX_GRID_Y = 65535
_MAX_GRID_X = 2**31 - 1
_ARGUMENT_TYPES = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong)
_LOGGER = logging.getLogger(__name__)
_LOCK = Lock()
_CONTEXT = local()
_INTERNAL = "cuda.bindings._internal"
_DYNAMIC_LIBS = "cuda.pathfinder._dynamic_libs"
_PLATFORM_LOADER = "load_dl_windows" if sys.platform == "win32" else "load_dl_linux"
_REQUIRED_SUBMODULES = {
    ("cuda.bindings", "utils"),
    (_DYNAMIC_LIBS, _PLATFORM_LOADER),
    ("cuda.pathfinder._binaries", "supported_nvidia_binaries"),
    ("cuda.pathfinder._binaries", "windows_nsight"),
    ("cuda.pathfinder._utils", "windows_arch"),
}
# Exact from-imports during initialization of bindings 13.5.1 and pathfinder 1.10.2.
# Both packages eagerly import their public APIs, even when only the driver is needed.
# An unrecognized name may be a bug in a working package and must remain retryable.
_REQUIRED_SYMBOLS: dict[str, tuple[str, ...]] = {
    "cuda.bindings._version": ("__version__",),
    "cuda.bindings.utils": ("_add_cuda_native_handle_getter",),
    "cuda.bindings.utils._envvar": ("envvar_bool",),
    "cuda.bindings.utils._nvvm_utils": ("check_nvvm_compiler_options",),
    "cuda.bindings.utils._ptx_utils": ("get_minimal_required_cuda_ver_from_ptx_ver", "get_ptx_ver"),
    "cuda.bindings.utils._version_check": ("warn_if_cuda_major_version_mismatch",),
    "cuda.pathfinder": ("load_nvidia_dynamic_lib",),
    "cuda.pathfinder._binaries.find_nvidia_binary_utility": ("find_nvidia_binary_utility",),
    "cuda.pathfinder._binaries.supported_nvidia_binaries": ("SUPPORTED_BINARIES",),
    f"{_DYNAMIC_LIBS}.canary_probe": ("resolve_ctk_root_via_canary",),
    f"{_DYNAMIC_LIBS}.descriptor_catalog": ("DESCRIPTOR_CATALOG", "DescriptorSpec", "LibRules"),
    f"{_DYNAMIC_LIBS}.lib_descriptor": ("LIB_DESCRIPTORS", "LibDescriptor"),
    f"{_DYNAMIC_LIBS}.load_dl_common": (
        "DynamicLibNotAvailableError",
        "DynamicLibNotFoundError",
        "DynamicLibUnknownError",
        "LoadedDL",
        "load_dependencies",
    ),
    f"{_DYNAMIC_LIBS}.load_nvidia_dynamic_lib": ("load_nvidia_dynamic_lib",),
    f"{_DYNAMIC_LIBS}.platform_loader": ("LOADER",),
    f"{_DYNAMIC_LIBS}.search_platform": (
        "FindResult",
        "NotFound",
        "SearchContext",
        "find_lib_in_dir",
        "find_lib_in_site_packages",
        "search_context",
    ),
    f"{_DYNAMIC_LIBS}.search_steps": (
        "EARLY_FIND_STEPS",
        "FindResult",
        "LATE_FIND_STEPS",
        "NotFound",
        "SearchContext",
        "derive_ctk_root",
        "find_via_ctk_root",
        "first_hit",
        "run_find_steps",
    ),
    f"{_DYNAMIC_LIBS}.subprocess_protocol": (
        "DYNAMIC_LIB_SUBPROCESS_CWD",
        "DynamicLibSubprocessPayload",
        "MODE_CANARY",
        "STATUS_OK",
        "build_dynamic_lib_subprocess_command",
        "parse_dynamic_lib_subprocess_payload",
    ),
    f"{_DYNAMIC_LIBS}.supported_nvidia_libs": ("ALL_AVAILABLE_LIBNAMES", "SUPPORTED_LIBNAMES"),
    "cuda.pathfinder._headers.find_nvidia_headers": (
        "LocatedHeaderDir",
        "find_nvidia_header_directory",
        "locate_nvidia_header_directory",
    ),
    "cuda.pathfinder._headers.header_descriptor": (
        "HEADER_DESCRIPTORS",
        "platform_include_subdirs",
        "resolve_conda_anchor",
        "system_install_dir_patterns",
    ),
    "cuda.pathfinder._headers.header_descriptor_catalog": ("HEADER_DESCRIPTOR_CATALOG", "HeaderDescriptorSpec"),
    "cuda.pathfinder._headers.supported_nvidia_headers": ("SUPPORTED_HEADERS_CTK",),
    "cuda.pathfinder._static_libs.find_bitcode_lib": (
        "BitcodeLibNotFoundError",
        "LocatedBitcodeLib",
        "SUPPORTED_BITCODE_LIBS",
        "find_bitcode_lib",
        "locate_bitcode_lib",
    ),
    "cuda.pathfinder._static_libs.find_static_lib": (
        "LocatedStaticLib",
        "SUPPORTED_STATIC_LIBS",
        "StaticLibNotFoundError",
        "find_static_lib",
        "locate_static_lib",
    ),
    "cuda.pathfinder._static_libs.locate_file": ("locate_file",),
    "cuda.pathfinder._utils.ctk_root_canary": ("CTK_ROOT_CANARY_ANCHOR_LIBNAMES",),
    "cuda.pathfinder._utils.env_vars": ("get_conda_prefix", "get_cuda_path_or_home"),
    "cuda.pathfinder._utils.find_sub_dirs": ("find_sub_dirs_all_sitepackages",),
    "cuda.pathfinder._utils.found_via": (
        "FOUND_VIA_CONDA",
        "FOUND_VIA_CUDA_PATH",
        "FOUND_VIA_PROGRAM_FILES",
        "FOUND_VIA_SITE_PACKAGES",
        "FOUND_VIA_SUPPORTED_INSTALL_DIR",
        "FOUND_VIA_SYSTEM_CTK_ROOT",
        "FOUND_VIA_SYSTEM_SEARCH",
        "FOUND_VIA_WAS_ALREADY_LOADED_FROM_ELSEWHERE",
    ),
    "cuda.pathfinder._utils.path_sort": ("numeric_aware_path_sort_key",),
    "cuda.pathfinder._utils.platform_aware": (
        "LINUX",
        "OsName",
        "Platform",
        "WINDOWS_ARM64",
        "WINDOWS_X64",
        "WindowsArch",
        "current_platform",
    ),
    "cuda.pathfinder._utils.resolve_path": ("resolve_path",),
    "cuda.pathfinder._utils.windows_arch": ("UnsupportedArchError", "windows_machine_arch"),
    "cuda.pathfinder._version": ("__version__",),
}
_REQUIRED_DRIVER_ATTRS = ("cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel", "cuModuleUnload")
_REQUIRED_NVRTC_ATTRS = (
    "nvrtcCreateProgram",
    "nvrtcCompileProgram",
    "nvrtcGetCUBINSize",
    "nvrtcGetCUBIN",
    "nvrtcDestroyProgram",
)

_SOURCE = b"""
using Size = unsigned long long;
using Byte = unsigned char;

template<int Op>
__device__ __forceinline__ void transform(
    const Byte* input, int p, Byte* output, Size size
) {
    const Size start = Size(blockIdx.y) * size;
    const Byte* src = input + start;
    Byte* dst = output + start;
    const Size base = Size(blockIdx.x) * 4096;
    if (base + 4096 <= size && ((Size(src) | Size(dst)) & 3) == 0) {
        const unsigned packed = p * 0x01010101u;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int index = threadIdx.x + 256 * step;
            const unsigned word = reinterpret_cast<const unsigned*>(src + base)[index];
            // Op is a template parameter. Only Solarize needs a comparison per byte.
            unsigned result;
            if (Op == 0) result = p > 255 ? word : word ^ __vcmpgeu4(word, packed);
            else if (Op == 1) result = word & packed;
            else result = word ^ packed;
            reinterpret_cast<unsigned*>(dst + base)[index] = result;
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            const Size index = base + step * 256 + threadIdx.x;
            if (index < size) {
                const Byte x = src[index];
                if (Op == 0) dst[index] = x >= p ? 255 - x : x;
                else if (Op == 1) dst[index] = x & p;
                else dst[index] = x ^ p;
            }
        }
    }
}

extern "C" __global__ void solarize(const Byte* x, const short* p, Byte* y, Size n) {
    transform<0>(x, max(0, int(p[blockIdx.y])), y, n);
}
extern "C" __global__ void posterize(const Byte* x, const Byte* p, Byte* y, Size n) {
    transform<1>(x, p[blockIdx.y], y, n);
}
extern "C" __global__ void invert(const Byte* x, const Byte* p, Byte* y, Size n) {
    transform<2>(x, p[blockIdx.y], y, n);
}

extern "C" __global__ void thresholds(short* dst, const double* draws, const float* choices, float p, double fixed) {
    const unsigned row = threadIdx.x;
    const double value = draws ? draws[row] : fixed;
    dst[row] = choices && choices[row] >= p ? 256 : (short)ceil(value * 255.);
}

// Philox4x32-10, one CUDA subsequence per image. A column uses the first
// word of exactly the block reserved by the corresponding torch random_.
__device__ unsigned word_at(Size seed, Size offset, unsigned row) {
    unsigned x = unsigned(offset >> 2), y = unsigned(offset >> 34);
    unsigned z = row, w = 0;
    unsigned key0 = unsigned(seed), key1 = unsigned(seed >> 32);
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        unsigned next_x = __umulhi(0xcd9e8d57u, z) ^ y ^ key0;
        unsigned next_z = __umulhi(0xd2511f53u, x) ^ w ^ key1;
        y = 0xcd9e8d57u * z;
        w = 0xd2511f53u * x;
        x = next_x;
        z = next_z;
        key0 += 0x9e3779b9u;
        key1 += 0xbb67ae85u;
    }
    return x;
}

__device__ float uniform_at(Size seed, Size offset, unsigned row) {
    return __uint2float_rn(word_at(seed, offset, row)) * 0x1p-32f + 0x1p-33f;
}

// Decode the same reserved word for every pixel block of an image.
// Unlike rand, the scalar Bernoulli kernel uses (0, 1] directly.
extern "C" __global__ void invert_draw(const Byte* x, Byte* y, Size n, float p, Size seed, Size offset) {
    const int mask = uniform_at(seed, offset, blockIdx.y) < p ? 255 : 0;
    transform<2>(x, mask, y, n);
}

// A single bit range needs at most two words per image: depth, then selection.
extern "C" __global__ void posterize_draw(
    const Byte* x, Byte* y, Size n, float p, Size seed, Size offset, unsigned range
) {
    const unsigned row = blockIdx.y;
    unsigned shift = range & 7;
    const unsigned width = range >> 3;
    if (width > 1) {
        shift += word_at(seed, offset, row) % width;
        offset += 4;
    }
    int mask = Byte(255u << shift);
    if (p < 1.0f) {
        const float draw = uniform_at(seed, offset, row);
        if ((draw == 1.0f ? 0.0f : draw) >= p) mask = 255;
    }
    transform<1>(x, mask, y, n);
}

extern "C" __global__ void sample_masks(
    Byte* dst, unsigned channels, Size ranges, float p, Size seed, Size offset
) {
    const unsigned row = threadIdx.x;
    Byte* out = dst + row * channels;
    for (unsigned i = 0; i < channels; ++i, ranges >>= 8) {
        unsigned shift = ranges & 7;
        const unsigned width = (ranges >> 3) & 7;
        if (width > 1) {
            shift += word_at(seed, offset, row) % width;
            offset += 4;
        }
        out[i] = Byte(255u << shift);
    }
    if (p < 1.0f) {
        // torch.rand converts the CUDA uniform interval (0, 1] to [0, 1).
        float draw = uniform_at(seed, offset, row);
        if ((draw == 1.0f ? 0.0f : draw) >= p) {
            for (unsigned i = 0; i < channels; ++i) out[i] = 255;
        }
    }
}
"""


class _Kernel(NamedTuple):
    module: Any
    functions: tuple[Any, ...]
    launch: Callable[..., tuple[Any]]


_KERNELS: dict[torch.device, _Kernel | None] = {}


class _UnavailableError(RuntimeError):
    """The device cannot prepare this optional kernel."""


_SETUP_FAILURES = {
    "NVRTC_ERROR_PROGRAM_CREATION_FAILURE",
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
        reason = f"CUDA byte transform failed with {status.name}"
        if status.name == "NVRTC_ERROR_OUT_OF_MEMORY":
            raise MemoryError(reason)
        if status.name == "CUDA_ERROR_OUT_OF_MEMORY":
            raise torch.cuda.OutOfMemoryError(reason)
        if preparing and status.name in _SETUP_FAILURES:
            raise _UnavailableError(reason)
        raise RuntimeError(reason)


def _incompatible_binary(path: str, message: str) -> bool:
    # dlerror() can drop errno even for ENOMEM during mmap. Only a format or link
    # failure establishes incompatibility. Propagate ambiguous OS failures for retry.
    owner, _, reason = message.partition(": ")
    if reason.startswith("version ") and reason.endswith(f" not found (required by {path})"):
        return True
    # A different filename alone cannot establish a DT_NEEDED relationship.
    # Leave such failures retryable at both extension import and lazy library load.
    if not path or owner != path:
        return False
    if reason.startswith(("undefined symbol: ", "wrong ELF class: ")):
        return True
    # A trailing strerror can turn an apparent short read into an I/O failure.
    if ": " in reason:
        return False
    # Missing object structure (e.g. PT_LOAD or PT_DYNAMIC) is a format error.
    # Failure to map an existing segment is not evidence of a malformed object.
    return reason.startswith(
        ("object file has no ", "invalid ELF ", "wrong ELF ", "ELF ", "only ET_DYN ", "cannot dynamically load ")
    ) or reason in {"file too short", "cannot read file data", "shared object cannot be dlopen()ed"}


def _new_context(error: BaseException, caller_error: BaseException | None) -> bool:
    # A handler around the public call is harmless. Preserve failures inside
    # the loader, except for an explicit cause that we inspect separately.
    context = error.__context__
    return context is not None and context is not caller_error and context is not error.__cause__


def _missing_library(error: ImportError | OSError) -> bool:
    if error.__cause__ is not None:
        return False
    # A named file can belong to unrelated I/O in an initializer. Only the
    # dlopen wrapper below identifies which file the loader was opening.
    if isinstance(error, OSError):
        if error.filename is not None:
            return False
        if error.errno is not None:
            return error.errno == errno.ENOENT
    message = str(error).casefold()
    return (
        isinstance(error, FileNotFoundError)
        or "no such file" in message
        or "the specified module could not be found" in message
    )


def _unavailable_library(error: RuntimeError, caller_error: BaseException | None) -> bool:
    cause = error.__cause__
    if _new_context(error, caller_error) or (cause is not None and _new_context(cause, caller_error)):
        return False
    # The bindings resolve native entry points on first use, after dlopen succeeds.
    kind = type(error)
    if kind is not RuntimeError:
        return (
            kind.__module__.startswith("cuda.bindings.")
            and kind.__name__ == "FunctionNotFoundError"
            and error.__cause__ is None
        )
    # cuda-pathfinder wraps dlopen on Linux and reports GetLastError directly on Windows.
    message = str(error)
    if message.startswith("Failed to load DLL at "):
        return cause is None and message.endswith((": Windows error 126", ": Windows error 193"))
    if not message.startswith("Failed to dlopen ") or not isinstance(cause, OSError) or cause.__cause__ is not None:
        return False
    path = message.removeprefix("Failed to dlopen ").partition(": ")[0]
    if cause.errno in (errno.ENOENT, errno.ENOEXEC):
        return cause.filename is None or cause.filename == path
    return _missing_library(cause) or (cause.errno is None and _incompatible_binary(path, str(cause)))


def _is_cuda_package(name: str) -> bool:
    return name in ("cuda", "cuda.bindings", "cuda.pathfinder") or name.startswith(
        ("cuda.bindings.", "cuda.pathfinder.")
    )


def _cuda_module_paths(name: str, path: str | None) -> list[str]:
    # A failed initializer can already have disappeared. Do not import it again to find its children.
    roots = getattr(sys.modules.get("cuda"), "__path__", ())
    folders = [Path(root, *name.split(".")[1:]) for root in roots]
    if path:
        return [str(folder) for folder in folders if Path(path) in (folder / "__init__.py", folder.with_suffix(".py"))]
    # Namespace packages have no file. Iterating a dynamic namespace can look up an already removed parent.
    locations = getattr(sys.modules.get(name), "__path__", ())
    known = getattr(locations, "_path", locations)
    return [str(folder) for folder in folders if str(folder) in known]


def _missing_cuda_symbol(error: ImportError) -> bool:
    parent = error.name or ""
    prefix, _, rest = str(error).partition("'")
    symbol, _, source = rest.partition("' from ")
    pair = (parent, symbol)
    if prefix != "cannot import name " or (
        pair not in _REQUIRED_SUBMODULES and symbol not in _REQUIRED_SYMBOLS.get(parent, ())
    ):
        return False
    origin = error.path or "unknown location"
    if source not in (
        f"'{parent}' ({origin})",
        f"partially initialized module '{parent}' (most likely due to a circular import) ({origin})",
    ):
        return False
    paths = _cuda_module_paths(parent, error.path)
    if not paths:
        return False
    module = sys.modules.get(parent)
    if module is not None and symbol in vars(module):
        return False
    if pair in _REQUIRED_SUBMODULES:
        return PathFinder.find_spec(symbol, paths) is None
    return module is not None


def _failure_frame(error: BaseException) -> FrameType | None:
    tb = error.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return tb.tb_frame if tb is not None else None


def _missing_cython_symbol(error: ImportError) -> bool:
    # Cython's __Pyx_ImportFrom raises ImportError("cannot import name <symbol>")
    # without populating name/path; identify the failing CUDA module from the frame.
    frame = _failure_frame(error)
    if frame is None or error.name is not None or error.path is not None:
        return False
    return (frame.f_globals.get("__name__"), str(error)) in {
        ("cuda.bindings.driver", "cannot import name _add_cuda_native_handle_getter"),
        ("cuda.bindings.driver", "cannot import name FastEnum"),
        ("cuda.bindings.nvrtc", "cannot import name FastEnum"),
        ("cuda.bindings._internal.driver", "cannot import name load_nvidia_dynamic_lib"),
        ("cuda.bindings._internal.nvrtc", "cannot import name load_nvidia_dynamic_lib"),
    }


def _binding_unavailable(module: str, error: ImportError, caller_error: BaseException | None) -> bool:
    if error.__cause__ is not None or _new_context(error, caller_error):
        return False
    if isinstance(error, ModuleNotFoundError):
        # Both packages import their own dependencies before the requested binding is available.
        missing = error.name or str(error).removeprefix("No module named ").strip("'")
        if not error.name and not all(part.isidentifier() for part in missing.split(".")):
            return False
        return _is_cuda_package(missing)
    if not error.name:
        return _missing_library(error) or _missing_cython_symbol(error)
    package, _, name = module.rpartition(".")
    if package == "cuda.bindings" and error.path:
        path = Path(error.path)
        if _binding_extension(name, error, path):
            return _extension_unavailable(path, error)
    return _missing_cuda_symbol(error)


def _redirected_binding(binding: str, name: str, error: ImportError) -> bool:
    # A finder can put a real binding outside the package. Check the failed
    # load's spec without running the finder or a package initializer again.
    tb = error.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_code.co_name == "create_module":
            spec = frame.f_locals.get("spec")
            if getattr(spec, "origin", None) == error.path:
                return bool(getattr(spec, "name", None) == f"cuda.bindings.{name}")
        tb = tb.tb_next
    # Cython strips the nested import frames when loading its companion.
    origin = _failure_frame(error)
    return (
        name == f"cy{binding}"
        and origin is not None
        and origin.f_code.co_name == f"init cuda.bindings.{binding}"
        and origin.f_globals.get("__name__") == f"cuda.bindings.{binding}"
    )


def _binding_extension(binding: str, error: ImportError, path: Path) -> bool:
    # CPython may report only a basename even for a foreign import inside cuda.bindings.
    name = path.name.partition(".")[0]
    if path.suffix not in (".so", ".pyd"):
        return False
    locations = getattr(sys.modules.get(_INTERNAL), "__path__", ())
    if str(path.parent) in locations:
        return error.name in (name, f"{_INTERNAL}.{name}")
    if name not in (binding, f"cy{binding}"):
        return False
    if error.name != name:
        return error.name == f"cuda.bindings.{name}"
    locations = getattr(sys.modules.get("cuda.bindings"), "__path__", ())
    return str(path.parent) in locations or _redirected_binding(binding, name, error)


def _extension_unavailable(path: Path, error: ImportError) -> bool:
    name = path.name.partition(".")[0]
    message = str(error)
    if message.startswith(f"DLL load failed while importing {name}: "):
        return message.endswith("The specified module could not be found.")
    if message == f"dynamic module does not define module export function (PyInit_{name})":
        return True
    # For a missing DT_NEEDED entry, dlerror names the dependency. ImportError
    # already identified the importing extension through its name and path.
    if ": cannot open shared object file: " in message:
        return _missing_library(error)
    return _incompatible_binary(str(path), message)


def _import_binding(module: str) -> ModuleType:
    caller_error = sys.exception()
    try:
        return import_module(module)
    except ImportError as error:
        if not _binding_unavailable(module, error, caller_error):
            raise
        raise _UnavailableError(str(error)) from error
    except OSError as error:
        if _new_context(error, caller_error) or not _missing_library(error):
            raise
        raise _UnavailableError(str(error)) from error


def _require_exception_type(module: ModuleType, name: str) -> type[Exception]:
    value = getattr(module, name, None)
    if not isinstance(value, type) or not issubclass(value, Exception):
        raise _UnavailableError(f"{module.__name__} does not expose {name}")
    return value


def _require_callables(module: ModuleType, names: tuple[str, ...]) -> None:
    for name in names:
        if not callable(getattr(module, name, None)):
            raise _UnavailableError(f"{module.__name__} does not expose {name}")


def _missing_loader_method(error: AttributeError, caller_error: BaseException | None) -> bool:
    # A successful first lookup never needs the other methods. Only inspect the failed access.
    if error.__cause__ is not None or _new_context(error, caller_error):
        return False
    frame = _failure_frame(error)
    loader = sys.modules.get(f"{_DYNAMIC_LIBS}.{_PLATFORM_LOADER}")
    return (
        frame is not None
        and frame.f_globals.get("__name__") == f"{_DYNAMIC_LIBS}.load_nvidia_dynamic_lib"
        and frame.f_code.co_name in ("_load_lib_no_cache", "_load_driver_lib_no_cache")
        and loader is not None
        and frame.f_globals.get("LOADER") is error.obj is loader
        and error.name in ("check_if_already_loaded_from_elsewhere", "load_with_abs_path", "load_with_system_search")
        and error.name not in vars(loader)
    )


@contextmanager
def _setup_calls(not_found: type[Exception]) -> Generator[None]:
    """Translate only optional component failures. Cleanup and execution are outside this scope."""
    caller_error = sys.exception()
    try:
        yield
    except AttributeError as error:
        if not _missing_loader_method(error, caller_error):
            raise
        raise _UnavailableError(str(error)) from error
    except OSError as error:
        if _new_context(error, caller_error) or not _missing_library(error):
            raise
        raise _UnavailableError(str(error)) from error
    except not_found as error:
        if error.__cause__ is not None or _new_context(error, caller_error):
            raise
        raise _UnavailableError(str(error)) from error
    except RuntimeError as error:
        if not _unavailable_library(error, caller_error):
            raise
        raise _UnavailableError(str(error)) from error


def _compile(rtc: ModuleType, arch: bytes, not_found: type[Exception]) -> bytearray:
    created = None
    try:
        with _setup_calls(not_found):
            created = rtc.nvrtcCreateProgram(_SOURCE, b"solarize.cu", 0, [], [])
            status, program = created
            _check(status, preparing=True)
            _check(rtc.nvrtcCompileProgram(program, 1, [arch])[0], preparing=True)
            status, size = rtc.nvrtcGetCUBINSize(program)
            _check(status, preparing=True)
            code = bytearray(size)
            _check(rtc.nvrtcGetCUBIN(program, code)[0], preparing=True)
            return code
    finally:
        if created is not None and not created[0]:
            _check(rtc.nvrtcDestroyProgram(created[1])[0])


def _load(driver: ModuleType, code: bytearray, device: torch.device, not_found: type[Exception]) -> None:
    loaded = None
    try:
        with _setup_calls(not_found):
            loaded = driver.cuModuleLoadData(code)
            status, module = loaded
            _check(status, preparing=True)
            functions = []
            for name in _NAMES:
                status, function = driver.cuModuleGetFunction(module, name)
                _check(status, preparing=True)
                functions.append(function)
        # Publish under the preparation lock before giving up ownership of the module.
        _KERNELS[device] = _Kernel(module, tuple(functions), driver.cuLaunchKernel)
    except BaseException:
        if loaded is not None and not loaded[0] and device not in _KERNELS:
            _check(driver.cuModuleUnload(loaded[1])[0])
        raise


def _prepare(device: torch.device) -> None:
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"--gpu-architecture=sm_{major}{minor}".encode()
    try:
        finder = _import_binding("cuda.pathfinder")
        not_found = _require_exception_type(finder, "DynamicLibNotFoundError")
        with _setup_calls(not_found):
            driver = _import_binding("cuda.bindings.driver")
            rtc = _import_binding("cuda.bindings.nvrtc")
        _require_callables(driver, _REQUIRED_DRIVER_ATTRS)
        _require_callables(rtc, _REQUIRED_NVRTC_ATTRS)
        _load(driver, _compile(rtc, arch, not_found), device, not_found)
    except _UnavailableError as error:
        # A log handler can retain its arguments, including the traceback and the input tensors.
        _LOGGER.warning("Using PyTorch for byte transforms on %s because NVRTC is unavailable: %s", device, str(error))
        _KERNELS[device] = None


def _kernel(device: torch.device) -> _Kernel | None:
    # A new host thread can report the right device but have no current
    # CUDA context. The raw stream getter alone does not initialize it.
    if getattr(_CONTEXT, "device", None) != device:
        torch.cuda.set_device(device)
        _CONTEXT.device = device
    if device not in _KERNELS:
        with _LOCK:
            if device not in _KERNELS:
                _prepare(device)
    return _KERNELS[device]


def _launch(
    values: torch.Tensor, params: torch.Tensor, op: int, groups: int, blocks: int, size: int
) -> torch.Tensor | None:
    kernel = _kernel(values.device)
    if kernel is None:
        return None
    output = torch.empty_like(values)
    args = (values.data_ptr(), params.data_ptr(), output.data_ptr(), size)
    stream = _raw_stream(values.get_device()) if _raw_stream is not None else torch.cuda.current_stream().cuda_stream
    (status,) = kernel.launch(
        kernel.functions[op], blocks, groups, 1, _THREADS, 1, 1, 0, stream, (args, _ARGUMENT_TYPES), 0
    )
    _check(status)
    return output


def _tracing() -> bool:
    # Raw driver writes bypass tracing and active PyTorch modes, even for plain tensors.
    return (
        torch.compiler.is_compiling()
        or (_transforms_active is not None and _transforms_active())
        or _is_tracing is None
        or _is_tracing()
        or _function_mode_enabled is None
        or _function_mode_enabled()
        or _dispatch_depth is None
        or _dispatch_depth() != 0
        or _included is None
        or _pre_dispatch is None
        or _included(_pre_dispatch)
    )


def _apply(values: torch.Tensor, params: torch.Tensor, op: int) -> torch.Tensor | None:
    # A group is one image or one channel plane for per-channel Posterize.
    if (
        _tracing()
        or type(values) is not torch.Tensor
        or type(params) is not torch.Tensor
        or not values.is_contiguous()
        or not params.is_contiguous()
        or values.is_neg()
        or params.is_neg()
    ):
        return None
    groups = params.numel()
    if not groups or groups > _MAX_GRID_Y:
        return None
    size = values.numel() // groups
    blocks = (size + _BLOCK_BYTES - 1) // _BLOCK_BYTES
    if not blocks or blocks > _MAX_GRID_X:
        return None
    index = values.get_device()
    if _current_device is not None and _current_device() == index:
        return _launch(values, params, op, groups, blocks, size)
    with torch.cuda.device(index):
        return _launch(values, params, op, groups, blocks, size)


def reserve_draw(
    batch_size: int, device: torch.device, generator: torch.Generator, p: float, draws: int = 1
) -> tuple[float, int, int] | None:
    """Reserve one Philox block per small CUDA draw, only after successful setup."""
    if _philox_state is None or batch_size > _THREADS or _current_device is None or _tracing():
        return None
    if device.index != _current_device() or torch.cuda.is_current_stream_capturing():
        return None
    if _KERNELS.get(device) is None and _kernel(device) is None:
        return None
    seed, offset, _ = _philox_state(generator, 4 * draws)
    return p, seed.item() & _U64, offset.item() & _U64


def _invert_arguments() -> tuple[ctypes.Array[ctypes.c_uint64], ctypes.Array[ctypes.c_void_p], int]:
    # cuLaunchKernel takes one pointer per argument. Each value occupies an
    # eight-byte slot, with four bytes of padding after the float probability.
    values = (ctypes.c_uint64 * 6)()
    start = ctypes.addressof(values)
    pointers = (ctypes.c_void_p * 6)(*(start + i * 8 for i in range(6)))
    return values, pointers, ctypes.addressof(pointers)


def mask_draw(
    values: torch.Tensor, device: torch.device, batch_size: int, draw: tuple[float, int, int], bit_range: int = 0
) -> torch.Tensor | None:
    p, seed, offset = draw
    index = device.index
    if values.dtype is not torch.uint8 or values.ndim != 4 or values.layout is not torch.strided:
        raise ValueError("Expected a strided uint8 batch of shape [B, C, H, W] on CPU or CUDA.")
    if not values.is_cuda or values.get_device() != index or values.size(0) != batch_size:
        raise ValueError("Expected one mask per image on the same device as the batch.")
    if type(values) is not torch.Tensor or not values.is_contiguous() or values.is_neg() or _tracing():
        return None
    size = values.numel() // batch_size
    blocks = (size + _BLOCK_BYTES - 1) // _BLOCK_BYTES
    if not blocks or blocks > _MAX_GRID_X or _current_device is None or _current_device() != index:
        return None
    kernel = _kernel(device)
    if kernel is None:
        return None
    output = torch.empty_like(values)
    stream = _raw_stream(index) if _raw_stream is not None else torch.cuda.current_stream().cuda_stream
    if bit_range:
        args = (values.data_ptr(), output.data_ptr(), size, p, seed, offset, bit_range)
        (status,) = kernel.launch(
            kernel.functions[_POSTERIZE_DRAW],
            blocks,
            batch_size,
            1,
            _THREADS,
            1,
            1,
            0,
            stream,
            (args, _POSTERIZE_DRAW_TYPES),
            0,
        )
    else:
        # Keep both arrays alive and private to this call until the driver
        # copies the arguments. A nested launch gets its own buffer.
        context = vars(_CONTEXT)
        slot = context.pop("invert", None) or _invert_arguments()
        _INVERT_VALUES.pack_into(slot[0], 0, values.data_ptr(), output.data_ptr(), size, p, seed, offset)
        (status,) = kernel.launch(
            kernel.functions[_INVERT_DRAW], blocks, batch_size, 1, _THREADS, 1, 1, 0, stream, slot[2], 0
        )
        context["invert"] = slot
    _check(status)
    return output


def sample_thresholds(
    batch_size: int, device: torch.device, generator: torch.Generator, low: float, high: float, p: float
) -> torch.Tensor | None:
    """Fuse the conversion to first inverted codes with the per-image selection."""
    if batch_size > _THREADS or _tracing() or _current_device is None:
        return None
    # Leave delicate intervals to the portable sampler, which corrects
    # uniform_'s handling of a rounded upper endpoint.
    if low != high and low + (high - low) * _LAST_UNIT >= high:
        return None
    index = _current_device()
    if index != device.index or torch.cuda.is_current_stream_capturing():
        return None
    kernel = _kernel(device)
    if kernel is None:
        return None
    output = torch.empty(batch_size, dtype=torch.int16, device=device)
    draws = None
    if low != high:
        draws = torch.empty(batch_size, dtype=torch.float64, device=device).uniform_(low, high, generator=generator)
    choices = torch.rand(batch_size, dtype=torch.float32, device=device, generator=generator) if p < 1 else None
    args = (
        output.data_ptr(),
        draws.data_ptr() if draws is not None else 0,
        choices.data_ptr() if choices is not None else 0,
        p,
        low,
    )
    stream = _raw_stream(index) if _raw_stream is not None else torch.cuda.current_stream().cuda_stream
    (status,) = kernel.launch(
        kernel.functions[_THRESHOLDS], 1, 1, 1, batch_size, 1, 1, 0, stream, (args, _THRESHOLD_TYPES), 0
    )
    _check(status)
    return output


@lru_cache(maxsize=128)
def _pack_ranges(pairs: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """Pack validated bit ranges once per configuration. Draws and masks stay local to the call."""
    ranges = draws = 0
    for channel, (low, high) in enumerate(pairs):
        ranges |= ((8 - high) | ((high - low + 1) << 3)) << (channel * 8)
        draws += low != high
    return ranges, draws


def sample_masks(
    batch_size: int,
    pairs: tuple[tuple[int, int], ...],
    p: float,
    generator: torch.Generator,
) -> torch.Tensor | None:
    """Generate the small CUDA plan in one launch, preserving PyTorch's per-column RNG reservations."""
    if _philox_state is None or batch_size > _THREADS or len(pairs) > _PACKED_RANGES or _tracing():
        return None
    device = generator.device
    index = device.index
    if index is None:
        # A generator created with device="cuda" may omit its index.
        # Only resolve an implicit device when the choice is unambiguous.
        if torch.cuda.device_count() != 1:
            return None
        index = 0
        device = torch.device("cuda", index)
    if _current_device is None or _current_device() != index or torch.cuda.is_current_stream_capturing():
        return None
    kernel = _kernel(device)
    if kernel is None:
        return None
    channels = len(pairs)
    ranges, draws = _pack_ranges(pairs)
    masks = torch.empty((batch_size, channels), dtype=torch.uint8, device=device)
    stream = _raw_stream(index) if _raw_stream is not None else torch.cuda.current_stream().cuda_stream
    # For one block per draw, PyTorch advances four positions per variable
    # column, then four for the common selection. Reserve only after setup.
    seed, offset, _ = _philox_state(generator, 4 * (draws + (p < 1)))
    args = (masks.data_ptr(), channels, ranges, p, seed.item() & _U64, offset.item() & _U64)
    (status,) = kernel.launch(kernel.functions[_SAMPLE], 1, 1, 1, batch_size, 1, 1, 0, stream, (args, _SAMPLE_TYPES), 0)
    _check(status)
    return masks


def solarize(values: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor | None:
    return _apply(values, thresholds, _SOLARIZE)


def posterize(values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor | None:
    return _apply(values, masks, _POSTERIZE)


def invert(values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor | None:
    return _apply(values, masks, _INVERT)
