"""Optional single-pass byte transforms sharing one CUDA module per device."""

from __future__ import annotations

import ctypes
import logging
import math
from functools import lru_cache
from struct import Struct
from threading import Lock, local

import torch

from ._capture import is_captured
from ._flip_rtc import Kernels, get_runtime, load_kernels
from ._rtc_errors import _CUDA_OUT_OF_MEMORY, _RtcSetupError

# CPU builds and some PyTorch releases omit these fast paths.
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)  # noqa: SLF001
_current_device = getattr(torch._C, "_cuda_getDevice", None)  # noqa: SLF001
_function_mode_enabled = getattr(torch._C, "_is_torch_function_mode_enabled", None)  # noqa: SLF001
_dispatch_depth = getattr(torch._C, "_len_torch_dispatch_stack", None)  # noqa: SLF001
_included = getattr(torch._C, "_dispatch_tls_is_dispatch_key_included", None)  # noqa: SLF001
_pre_dispatch = getattr(getattr(torch._C, "DispatchKey", None), "PreDispatch", None)  # noqa: SLF001
_philox_state = getattr(torch.Generator, "philox_state", None)
_SOLARIZE, _POSTERIZE, _INVERT, _SAMPLE, _THRESHOLDS, _INVERT_DRAW, _POSTERIZE_DRAW = range(7)
_NAMES = (b"solarize", b"posterize", b"invert", b"sample_masks", b"thresholds", b"invert_draw", b"posterize_draw")
# cuLaunchKernel reads each argument through its own pointer. Use one eight-byte slot
# per scalar, padding 32-bit floats and unsigned integers up to the next slot.
_LAYOUTS = (
    Struct("@QQQQ"),  # solarize
    Struct("@QQQQ"),  # posterize
    Struct("@QQQQ"),  # invert
    Struct("@QI4xQf4xQQ"),  # sample_masks
    Struct("@QQQf4xd"),  # thresholds
    Struct("@QQQf4xQQ"),  # invert_draw
    Struct("@QQQf4xQQI4x"),  # posterize_draw
)
_LOGGER = logging.getLogger(__name__)
_PACKED_RANGES = 8
_U64 = (1 << 64) - 1
_THREADS = 256
_LAST_UNIT = math.nextafter(1.0, 0.0)
_BLOCK_BYTES = 4096
_MAX_GRID_Y = 65535
_MAX_GRID_X = 2**31 - 1
_LOCK = Lock()
_CONTEXT = local()
_KERNELS: dict[torch.device, Kernels | None] = {}

_SOURCE = """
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

extern "C" __global__ void thresholds(short* dst, const double* draws, const float* choices, float p, double offset) {
    const unsigned row = threadIdx.x;
    const double value = draws ? __dadd_rn(draws[row], offset) : offset;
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
    // Zero is not a valid packed bit range. It denotes an Invert mask.
    if (!ranges) {
        dst[row] = uniform_at(seed, offset, row) < p ? 255 : 0;
        return;
    }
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


def _kernel(device: torch.device) -> Kernels | None:
    # A new host thread can report the right device but have no current
    # CUDA context. The raw stream getter alone does not initialize it.
    if getattr(_CONTEXT, "device", None) != device:
        torch.cuda.set_device(device)
        _CONTEXT.device = device
    if device not in _KERNELS:
        with _LOCK:
            if device not in _KERNELS:
                try:
                    runtime = get_runtime(device)
                    _KERNELS[device] = None if runtime is None else load_kernels(_SOURCE, runtime, _NAMES)
                except _RtcSetupError as error:
                    _LOGGER.warning("Using PyTorch for byte transforms on %s: %s", device, str(error))
                    _KERNELS[device] = None
    return _KERNELS[device]


def _arguments() -> tuple[ctypes.Array[ctypes.c_uint64], ctypes.Array[ctypes.c_void_p]]:
    slots = max(layout.size for layout in _LAYOUTS) // 8
    values = (ctypes.c_uint64 * slots)()
    start = ctypes.addressof(values)
    pointers = (ctypes.c_void_p * slots)(*(start + i * 8 for i in range(slots)))
    return values, pointers


def _run(
    kernel: Kernels,
    op: int,
    index: int,
    blocks: int,
    groups: int,
    threads: int,
    args: tuple[int | float, ...],
) -> None:
    stream = _raw_stream(index) if _raw_stream is not None else torch.cuda.current_stream().cuda_stream
    # A nested launch on this thread needs its own buffer until the driver copies these arguments.
    context = vars(_CONTEXT)
    slot = context.pop("arguments", None) or _arguments()
    _LAYOUTS[op].pack_into(slot[0], 0, *args)
    status = kernel.launch(
        kernel.functions[op], blocks, groups, 1, threads, 1, 1, 0, ctypes.c_void_p(stream), slot[1], None
    )
    context["arguments"] = slot
    if status:
        error = torch.cuda.OutOfMemoryError if status == _CUDA_OUT_OF_MEMORY else RuntimeError
        raise error(f"CUDA byte transform launch failed with status {status}")


def _launch(
    values: torch.Tensor, params: torch.Tensor, op: int, groups: int, blocks: int, size: int
) -> torch.Tensor | None:
    kernel = _kernel(values.device)
    if kernel is None:
        return None
    output = torch.empty_like(values)
    args = (values.data_ptr(), params.data_ptr(), output.data_ptr(), size)
    _run(kernel, op, values.get_device(), blocks, groups, _THREADS, args)
    return output


def _tracing() -> bool:
    # Raw driver writes bypass tracing and active PyTorch modes, even for plain tensors.
    return (
        is_captured()
        or _function_mode_enabled is None
        or _function_mode_enabled()
        or _dispatch_depth is None
        or _dispatch_depth() != 0
        or _included is None
        or _pre_dispatch is None
        or _included(_pre_dispatch)
    )


def _dense_images(values: torch.Tensor) -> bool:
    # A shared mask or threshold commutes with any pixel order within one image.
    # In both layouts empty_like preserves that order without copying the input.
    batch_stride, channel_stride, row_stride, column_stride = values.stride()
    if channel_stride == 1 and values.is_contiguous(memory_format=torch.channels_last):
        return True
    if row_stride != 1:
        return False
    # H and W may be transposed. Require tightly packed columns, channel planes and images.
    _, channels, height, width = values.shape
    return column_stride == height and channel_stride == height * width and batch_stride == channels * channel_stride


def _apply(values: torch.Tensor, params: torch.Tensor, op: int) -> torch.Tensor | None:
    # A group is one image or one channel plane for per-channel Posterize.
    if (
        _tracing()
        or type(values) is not torch.Tensor
        or type(params) is not torch.Tensor
        or (not values.is_contiguous() and (params.ndim != 1 or not _dense_images(values)))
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


def mask_draw(
    values: torch.Tensor, device: torch.device, batch_size: int, draw: tuple[float, int, int], bit_range: int = 0
) -> torch.Tensor | None:
    p, seed, offset = draw
    index = device.index
    if values.dtype is not torch.uint8 or values.ndim != 4 or values.layout is not torch.strided:
        raise ValueError("Expected a strided uint8 batch of shape [B, C, H, W] on CPU or CUDA.")
    if not values.is_cuda or values.get_device() != index or values.size(0) != batch_size:
        raise ValueError("Expected one mask per image on the same device as the batch.")
    if (
        type(values) is not torch.Tensor
        or values.is_neg()
        or _tracing()
        or (not values.is_contiguous() and not _dense_images(values))
    ):
        return None
    size = values.numel() // batch_size
    blocks = (size + _BLOCK_BYTES - 1) // _BLOCK_BYTES
    if not blocks or blocks > _MAX_GRID_X or _current_device is None or _current_device() != index:
        return None
    kernel = _kernel(device)
    if kernel is None:
        return None
    output = torch.empty_like(values)
    args = (values.data_ptr(), output.data_ptr(), size, p, seed, offset)
    if bit_range:
        _run(kernel, _POSTERIZE_DRAW, index, blocks, batch_size, _THREADS, (*args, bit_range))
    else:
        _run(kernel, _INVERT_DRAW, index, blocks, batch_size, _THREADS, args)
    return output


def sample_thresholds(
    batch_size: int, device: torch.device, generator: torch.Generator, low: float, high: float, p: float
) -> torch.Tensor | None:
    """Fuse the conversion to first inverted codes with the per-image selection."""
    if batch_size > _THREADS or _tracing() or _current_device is None:
        return None
    # Keep the portable sampler when even scaling a unit draw can round up to the width.
    width = high - low
    last = width * _LAST_UNIT
    if low != high and last >= width:
        return None
    index = _current_device()
    if index != device.index or torch.cuda.is_current_stream_capturing():
        return None
    kernel = _kernel(device)
    if kernel is None:
        return None
    output = torch.empty(batch_size, dtype=torch.int16, device=device)
    draws = None
    offset = low
    if low != high:
        draws = torch.empty(batch_size, dtype=torch.float64, device=device)
        if low + last < high:
            draws.uniform_(low, high, generator=generator)
            offset = 0.0
        else:
            # uniform_ wraps a rounded upper endpoint to low. Add low in the conversion kernel instead.
            draws.uniform_(0, width, generator=generator)
    choices = torch.rand(batch_size, dtype=torch.float32, device=device, generator=generator) if p < 1 else None
    args = (
        output.data_ptr(),
        draws.data_ptr() if draws is not None else 0,
        choices.data_ptr() if choices is not None else 0,
        p,
        offset,
    )
    _run(kernel, _THRESHOLDS, index, 1, 1, batch_size, args)
    return output


@lru_cache(maxsize=128)
def _pack_ranges(pairs: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """Pack validated bit ranges once per configuration. Draws and masks stay local to the call."""
    ranges = draws = 0
    for channel, (low, high) in enumerate(pairs):
        ranges |= ((8 - high) | ((high - low + 1) << 3)) << (channel * 8)
        draws += low != high
    return ranges, draws


def replay_masks(
    shape: tuple[int, ...], device: torch.device, code: int, draw: tuple[float, int, int]
) -> torch.Tensor | None:
    """Decode a previously reserved draw into one editable mask per image."""
    index = device.index
    if index is None or _current_device is None or _current_device() != index or _tracing():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    kernel = _kernel(device)
    if kernel is None:
        return None
    p, seed, offset = draw
    masks = torch.empty(shape, dtype=torch.uint8, device=device)
    _run(kernel, _SAMPLE, index, 1, 1, shape[0], (masks.data_ptr(), 1, code, p, seed, offset))
    return masks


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
    # For one block per draw, PyTorch advances four positions per variable
    # column, then four for the common selection. Reserve only after setup.
    seed, offset, _ = _philox_state(generator, 4 * (draws + (p < 1)))
    args = (masks.data_ptr(), channels, ranges, p, seed.item() & _U64, offset.item() & _U64)
    _run(kernel, _SAMPLE, index, 1, 1, batch_size, args)
    return masks


def solarize(values: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor | None:
    return _apply(values, thresholds, _SOLARIZE)


def posterize(values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor | None:
    return _apply(values, masks, _POSTERIZE)


def invert(values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor | None:
    return _apply(values, masks, _INVERT)
