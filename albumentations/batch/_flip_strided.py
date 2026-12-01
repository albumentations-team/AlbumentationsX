"""Predicated in-place swaps for strided CUDA and ROCm tensors."""

import ctypes
from collections import deque
from functools import cache, lru_cache
from math import prod
from threading import local

import torch

from ._flip_rtc import device_info, get_runtime, launch_flip

_BLOCK_SIZE = 256
_MAX_GRID_DIM = 65535
_MAX_RECENT_IMAGES = 32
_RECENT_IMAGES = local()
_SOURCE = """
using Offset = unsigned long long;
constexpr int axes = AXIS_COUNT;
constexpr unsigned int pairs_per_lane = PAIRS_PER_LANE;
constexpr int reverse_bytes = REVERSE_BYTES;
constexpr bool dense = reverse_bytes >= 0;
constexpr bool horizontal = reverse_bytes > 0;
using DenseWord = DENSE_WORD;
struct Layout {
    Offset batch, batch_stride, pairs, flip_span;
    union { unsigned int flip_axis, row_shift; };
    unsigned int word_bytes;
    union {
        struct { Offset sizes[axes < 2 ? 2 : axes], strides[axes < 2 ? 2 : axes]; } strided;
        struct { Offset width, columns, planes, plane_words; } dense;
    };
};

template <class Word>
__device__ void swap_words(void* data, Offset first, Offset second) {
    auto words = static_cast<Word*>(data);
    Word left = words[first], right = words[second];
    words[first] = right;
    words[second] = left;
}

__device__ DenseWord reflect_word(DenseWord pixels) {
    Offset word = pixels;
    if (reverse_bytes == 1 && sizeof(DenseWord) >= 2)
        word = ((word & 0x00ff00ff00ff00ffULL) << 8) | ((word >> 8) & 0x00ff00ff00ff00ffULL);
    if (horizontal && reverse_bytes <= 2 && sizeof(DenseWord) >= 4)
        word = ((word & 0x0000ffff0000ffffULL) << 16) | ((word >> 16) & 0x0000ffff0000ffffULL);
    if (horizontal && reverse_bytes <= 4 && sizeof(DenseWord) == 8)
        word = (word << 32) | (word >> 32);
    return static_cast<DenseWord>(word);
}

template <class Index>
__device__ void swap_dense(DenseWord* words, const Layout& layout, Index slot) {
    const Index row = slot >> layout.row_shift;
    const Index col = slot - (row << layout.row_shift);
    if (col >= static_cast<Index>(layout.dense.columns)) return;
    const Index first = row * static_cast<Index>(layout.dense.width) + col;
    const Index second = first + static_cast<Index>(layout.flip_span) - 2 * (horizontal ? col : first - col);
    DenseWord left = words[first], right = words[second];
    words[first] = reflect_word(right);
    words[second] = reflect_word(left);
}

template <class Index>
__device__ void swap_pair(void* data, const Layout& layout, Offset base, Index pair) {
    if (dense) {
        swap_dense(static_cast<DenseWord*>(data) + base, layout, pair);
        return;
    }
    Offset first = base, second = base + layout.flip_span;
    #pragma unroll
    for (int axis = 0; axis < axes; ++axis) {
        Index coordinate = pair;
        if (axis + 1 < axes) {
            Index size = static_cast<Index>(layout.strided.sizes[axis]);
            coordinate = pair % size;
            pair /= size;
        }
        Offset shift = coordinate * layout.strided.strides[axis];
        first += shift;
        second = axis == layout.flip_axis ? second - shift : second + shift;
    }
    switch (layout.word_bytes) {
        case 1: swap_words<unsigned char>(data, first, second); break;
        case 2: swap_words<unsigned short>(data, first, second); break;
        case 4: swap_words<unsigned int>(data, first, second); break;
        case 8: swap_words<unsigned long long>(data, first, second); break;
    }
}

__device__ __forceinline__ void swap_index(void* data, const Layout& layout, Offset base, Offset pair) {
    if (layout.pairs <= 0xffffffffULL && (!dense || layout.dense.plane_words <= 0xffffffffULL))
        swap_pair(data, layout, base, static_cast<unsigned int>(pair));
    else
        swap_pair(data, layout, base, pair);
}

__device__ __forceinline__ void swap_grouped(void* data, const Layout& layout, Offset base) {
    // Dense slots are coalesced. Step-two crops group neighboring pairs for each lane or pair of lanes.
    const unsigned int lanes = dense ? blockDim.x : (pairs_per_lane == 3 ? 1 : 2);
    const unsigned int first = dense ? threadIdx.x
        : (threadIdx.x / lanes) * (lanes * pairs_per_lane) + threadIdx.x % lanes;
    const Offset tile_size = static_cast<Offset>(blockDim.x) * pairs_per_lane;
    for (Offset tile = static_cast<Offset>(blockIdx.x) * tile_size;
         tile < layout.pairs; tile += static_cast<Offset>(gridDim.x) * tile_size) {
        #pragma unroll
        for (unsigned int i = 0; i < pairs_per_lane; ++i) {
            const Offset pair = tile + first + lanes * i;
            if (pair >= layout.pairs) break;
            swap_index(data, layout, base, pair);
        }
    }
}

extern "C" __global__ void flip_pairs(void* data, const unsigned char* selected, const Layout layout) {
    const Offset start = static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x;
    const Offset step = static_cast<Offset>(gridDim.x) * blockDim.x;
    for (Offset sample = blockIdx.z; sample < layout.batch; sample += gridDim.z) {
        if (!selected[sample]) continue;
        const bool grouped = dense || (pairs_per_lane > 1 && (layout.batch == 1 ||
            __syncthreads_and(threadIdx.x >= layout.batch || selected[threadIdx.x])));
        const Offset planes = dense ? layout.dense.planes : 1;
        for (Offset plane = blockIdx.y; plane < planes; plane += gridDim.y) {
            const Offset base = sample * layout.batch_stride
                + (dense ? plane * layout.dense.plane_words : 0);
            if (grouped) {
                swap_grouped(data, layout, base);
            } else {
                for (Offset pair = start; pair < layout.pairs; pair += step)
                    swap_index(data, layout, base, pair);
            }
        }
    }
}
"""


@lru_cache(maxsize=64)
def _layout_type(
    axes: int, pairs_per_lane: int, reverse_bytes: int = -1, dense_bytes: int = 1
) -> tuple[str, type[ctypes.Structure]]:
    # The kernel takes this structure by value. Only the collapsed rank affects its ABI.
    axis_array = ctypes.c_uint64 * max(axes, 2)

    class Layout(ctypes.Structure):
        _fields_ = (
            ("batch", ctypes.c_uint64),
            ("batch_stride", ctypes.c_uint64),
            ("pairs", ctypes.c_uint64),
            ("flip_span", ctypes.c_uint64),
            ("flip_axis", ctypes.c_uint32),
            ("word_bytes", ctypes.c_uint32),
            ("sizes", axis_array),
            ("strides", axis_array),
        )

    word = {1: "unsigned char", 2: "unsigned short", 4: "unsigned int", 8: "unsigned long long"}[dense_bytes]
    source = (
        _SOURCE.replace("AXIS_COUNT", str(axes))
        .replace("PAIRS_PER_LANE", str(pairs_per_lane))
        .replace("REVERSE_BYTES", str(reverse_bytes))
        .replace("DENSE_WORD", word)
    )
    return source, Layout


@cache
def _l2_cache_bytes(device: torch.device) -> int:
    return device_info(device)[1]


def _streams_single_image(values: torch.Tensor) -> bool:
    # A horizontal step-two scan touches about twice the logical pixel bytes in cache lines.
    image_bytes = 2 * values.nbytes
    capacity = _l2_cache_bytes(values.device) // image_bytes
    if capacity == 0:
        return True
    if capacity > _MAX_RECENT_IMAGES:
        # Small images use one pair per lane without tracking their addresses.
        return False
    # Track addresses only. A CPU thread can submit a whole batch one image at a time or revisit one crop.
    key = (values.get_device(), image_bytes)
    if getattr(_RECENT_IMAGES, "key", None) != key:
        _RECENT_IMAGES.key = key
        _RECENT_IMAGES.addresses = deque(maxlen=capacity)
    address = values.data_ptr()
    recent = _RECENT_IMAGES.addresses
    reused = address in recent
    if reused:
        recent.remove(address)
    recent.append(address)
    return not reused


def _dense_layout(
    shape: tuple[int, ...],
    batch_stride: int,
    dim: int,
    pixel_bytes: int,
    dense_bytes: int,
) -> tuple[str, ctypes.Structure, tuple[int, int, int]]:
    height, width = shape[-2:]
    horizontal = dim == -1
    pack = dense_bytes // pixel_bytes
    if width % ((2 if horizontal else 1) * pack):
        pack, dense_bytes = 1, pixel_bytes
    width //= pack
    rows, cols = (height, width // 2) if horizontal else (height // 2, width)
    shift = (cols - 1).bit_length()
    slots = rows << shift
    planes = prod(shape[1:-2])
    source, layout_type = _layout_type(2, 4, pixel_bytes if horizontal else 0, dense_bytes)
    # The dense member of Layout's union holds four words in the same space as two size and two stride entries.
    axis = ctypes.c_uint64 * 2
    layout = layout_type(
        shape[0],
        batch_stride // pack,
        slots,
        width - 1 if horizontal else (height - 1) * width,
        shift,
        dense_bytes,
        axis(width, cols),
        axis(planes, height * width),
    )
    grid = (
        min((slots + 4 * _BLOCK_SIZE - 1) // (4 * _BLOCK_SIZE), _MAX_GRID_DIM),
        min(planes, _MAX_GRID_DIM),
        min(shape[0], _MAX_GRID_DIM),
    )
    return source, layout, grid


@lru_cache(maxsize=128)
def _layout(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    word_bytes: int,
    dim: int,
    device: torch.device,
    streaming_image: bool,
    dense_bytes: int,
) -> tuple[str, ctypes.Structure, tuple[int, int, int]]:
    if dense_bytes:
        return _dense_layout(shape, strides[0], dim, word_bytes, dense_bytes)
    # Enumerate one half of the flip axis. Each logical index owns both pixels of its pair.
    sizes: list[int] = []
    steps: list[int] = []
    flip_axis = -1
    # Adjacent GPU lanes visit the closest physical addresses even for transposes and channels-last rasters.
    for axis in sorted(range(1, len(shape)), key=strides.__getitem__):
        is_flip = axis == len(shape) + dim
        size = shape[axis] // 2 if is_flip else shape[axis]
        if size == 1:
            continue
        stride = strides[axis]
        if sizes and not is_flip and flip_axis != len(sizes) - 1 and stride == sizes[-1] * steps[-1]:
            sizes[-1] *= size
        else:
            if is_flip:
                flip_axis = len(sizes)
            sizes.append(size)
            steps.append(stride)
    pairs = prod(sizes)
    grouped = (
        dim == -1
        and strides[-1] == 2
        and word_bytes in (1, 4)
        and pairs > _BLOCK_SIZE
        and shape[0] <= _BLOCK_SIZE
        and (streaming_image or 2 * prod(shape) * word_bytes > _l2_cache_bytes(device))
    )
    pairs_per_lane = 1
    if grouped:
        pairs_per_lane = 3 if shape[0] == 1 and word_bytes == 4 else 4
    source, layout_type = _layout_type(len(sizes), pairs_per_lane)
    axis_array = ctypes.c_uint64 * max(len(sizes), 2)
    # When the half-axis is a singleton, its coordinate is always zero.
    layout = layout_type(
        shape[0],
        strides[0],
        pairs,
        (shape[dim] - 1) * strides[dim],
        flip_axis,
        word_bytes,
        axis_array(*sizes),
        axis_array(*steps),
    )
    tile_size = _BLOCK_SIZE * pairs_per_lane
    grid = (min((pairs + tile_size - 1) // tile_size, _MAX_GRID_DIM), 1, min(shape[0], _MAX_GRID_DIM))
    return source, layout, grid


def try_flip(values: torch.Tensor, selected: torch.Tensor, dim: int) -> bool:
    """Swap disjoint pixel pairs on the current stream, or return False before any writes."""
    runtime = get_runtime(values.device)
    if runtime is None:
        return False
    shape, strides, word_bytes = tuple(values.shape), values.stride(), values.element_size()
    streaming = (
        shape[0] == 1 and dim == -1 and strides[-1] == 2 and word_bytes in (1, 4) and _streams_single_image(values)
    )
    dense_bytes = (8 if values.data_ptr() % 8 == 0 else word_bytes) if values.is_contiguous() else 0
    source, layout, grid = _layout(shape, strides, word_bytes, dim, values.device, streaming, dense_bytes)
    launch_flip(source, values, selected, layout, grid, runtime)
    return True
