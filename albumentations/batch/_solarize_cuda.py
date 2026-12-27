"""Optional single-pass solarization using the CUDA Python bindings shipped with CUDA builds of PyTorch."""

from __future__ import annotations

import ctypes
import errno
import logging
import sys
from contextlib import contextmanager
from importlib import import_module
from importlib.machinery import PathFinder
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import FrameType, ModuleType

_THREADS = 256
_BLOCK_BYTES = 4096
_MAX_GRID_Y = 65535
_MAX_GRID_X = 2**31 - 1
_ARGUMENT_TYPES = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong)
_LOGGER = logging.getLogger(__name__)
_LOCK = Lock()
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
        reason = f"Solarize failed with {status.name}"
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


def _missing_library(error: ImportError | OSError) -> bool:
    if error.__cause__ is not None:
        return False
    if isinstance(error, OSError) and error.errno is not None:
        return error.errno == errno.ENOENT
    message = str(error).casefold()
    return (
        isinstance(error, FileNotFoundError)
        or "no such file" in message
        or "the specified module could not be found" in message
    )


def _unavailable_library(error: RuntimeError) -> bool:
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
    cause = error.__cause__
    if message.startswith("Failed to load DLL at "):
        return cause is None and message.endswith((": Windows error 126", ": Windows error 193"))
    if not message.startswith("Failed to dlopen ") or not isinstance(cause, OSError) or cause.__cause__ is not None:
        return False
    path = message.removeprefix("Failed to dlopen ").partition(": ")[0]
    if cause.errno == errno.ENOEXEC:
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
    if error.__cause__ is not None or (error.__context__ is not None and error.__context__ is not caller_error):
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
        if _binding_extension(name, error.name, path):
            return _extension_unavailable(path, error)
    return _missing_cuda_symbol(error)


def _binding_extension(binding: str, reported: str, path: Path) -> bool:
    # CPython may report just the basename. For a nested extension require its
    # actual package directory as well, since names like utils are not unique.
    name = path.name.partition(".")[0]
    if path.suffix not in (".so", ".pyd"):
        return False
    if name in (binding, f"cy{binding}") and reported in (name, f"cuda.bindings.{name}"):
        return True
    locations = getattr(sys.modules.get(_INTERNAL), "__path__", ())
    return reported in (name, f"{_INTERNAL}.{name}") and str(path.parent) in locations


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
        if not _missing_library(error):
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
    if error.__cause__ is not None or (error.__context__ is not None and error.__context__ is not caller_error):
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
    except not_found as error:
        if error.__cause__ is not None:
            raise
        raise _UnavailableError(str(error)) from error
    except OSError as error:
        if not _missing_library(error):
            raise
        raise _UnavailableError(str(error)) from error
    except RuntimeError as error:
        if not _unavailable_library(error):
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
            status, function = driver.cuModuleGetFunction(module, b"solarize")
            _check(status, preparing=True)
        # Publish under the preparation lock before giving up ownership of the module.
        _KERNELS[device] = _Kernel(module, function, driver.cuLaunchKernel)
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
        _LOGGER.warning("Using PyTorch for Solarize on %s because NVRTC is unavailable: %s", device, str(error))
        _KERNELS[device] = None


def _kernel(device: torch.device) -> _Kernel | None:
    if device not in _KERNELS:
        with _LOCK:
            if device not in _KERNELS:
                _prepare(device)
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
