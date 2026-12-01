"""Predicated in-place swaps for strided CUDA and ROCm tensors."""

import ctypes
from collections import deque
from functools import cache, lru_cache
from math import prod
from threading import local

import torch

from ._flip_rtc import launch_flip

_BLOCK_SIZE = 256
_MAX_GRID_DIM = 65535
_MAX_RECENT_IMAGES = 32
_RECENT_IMAGES = local()
_SOURCE = """
using Offset = unsigned long long;
constexpr int axes = AXIS_COUNT;
constexpr unsigned int pairs_per_lane = PAIRS_PER_LANE;
struct Layout {
    Offset batch, batch_stride, pairs, flip_span;
    unsigned int flip_axis, word_bytes;
    Offset sizes[axes ? axes : 1], strides[axes ? axes : 1];
};

template <class Word>
__device__ void swap_words(void* data, Offset first, Offset second) {
    auto words = static_cast<Word*>(data);
    Word left = words[first], right = words[second];
    words[first] = right;
    words[second] = left;
}

template <class Index>
__device__ void swap_pair(void* data, const Layout& layout, Offset base, Index pair) {
    Offset first = base, second = base + layout.flip_span;
    #pragma unroll
    for (int axis = 0; axis < axes; ++axis) {
        Index coordinate = pair;
        if (axis + 1 < axes) {
            Index size = static_cast<Index>(layout.sizes[axis]);
            coordinate = pair % size;
            pair /= size;
        }
        Offset shift = coordinate * layout.strides[axis];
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
    if (layout.pairs <= 0xffffffffULL)
        swap_pair(data, layout, base, static_cast<unsigned int>(pair));
    else
        swap_pair(data, layout, base, pair);
}

__device__ __forceinline__ void swap_grouped(void* data, const Layout& layout, Offset base) {
    // A lane owns three consecutive pairs, or two neighbors share a run of eight.
    constexpr unsigned int lanes = pairs_per_lane == 3 ? 1 : 2;
    const unsigned int first = (threadIdx.x / lanes) * (lanes * pairs_per_lane) + threadIdx.x % lanes;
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
    for (Offset sample = blockIdx.y; sample < layout.batch; sample += gridDim.y) {
        if (!selected[sample]) continue;
        const Offset base = sample * layout.batch_stride;
        if (pairs_per_lane > 1 && (layout.batch == 1 || __syncthreads_and(
                threadIdx.x >= layout.batch || selected[threadIdx.x]))) {
            swap_grouped(data, layout, base);
        } else {
            for (Offset pair = start; pair < layout.pairs; pair += step)
                swap_index(data, layout, base, pair);
        }
    }
}
"""


@lru_cache(maxsize=64)
def _layout_type(axes: int, pairs_per_lane: int) -> tuple[str, type[ctypes.Structure]]:
    # The kernel takes this structure by value. Only the collapsed rank affects its ABI.
    axis_array = ctypes.c_uint64 * max(axes, 1)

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

    source = _SOURCE.replace("AXIS_COUNT", str(axes)).replace("PAIRS_PER_LANE", str(pairs_per_lane))
    return source, Layout


@cache
def _l2_cache_bytes(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).L2_cache_size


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


@lru_cache(maxsize=128)
def _layout(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    word_bytes: int,
    dim: int,
    device: torch.device,
    streaming_image: bool,
) -> tuple[str, ctypes.Structure, tuple[int, int, int]]:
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
    axis_array = ctypes.c_uint64 * max(len(sizes), 1)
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
    grid = (min((pairs + tile_size - 1) // tile_size, _MAX_GRID_DIM), min(shape[0], _MAX_GRID_DIM), 1)
    return source, layout, grid


_OP = "albumentationsx::flip_strided_"
torch.library.define(_OP, "(Tensor(a!) values, Tensor selected, int dim) -> ()")
# Swapping stored pixels commutes with negation, so a negative view can keep its original storage.
torch.library.impl(_OP, "Negative", torch.library.fallthrough_kernel)


def _has_pairs(values: torch.Tensor, selected: torch.Tensor, dim: int) -> bool:
    # The dispatcher also exposes this operator directly through torch.ops.
    if (
        values.layout != torch.strided
        or values.ndim < 3
        or dim not in (-2, -1)
        or values.element_size() not in (1, 2, 4, 8)
    ):
        raise ValueError("CUDA flip requires a strided raster with 1-, 2-, 4- or 8-byte pixels and a spatial axis.")
    if (
        selected.device != values.device
        or selected.dtype != torch.bool
        or selected.shape != (values.size(0),)
        or not selected.is_contiguous()
    ):
        raise ValueError("CUDA flip requires one contiguous boolean flag per sample on the raster's device.")
    return values.numel() != 0 and values.size(dim) >= 2


@torch.library.impl(_OP, "cuda")
def _run_flip(values: torch.Tensor, selected: torch.Tensor, dim: int) -> None:
    """Swap disjoint pixel pairs on the current stream, consulting each sample flag on the device."""
    if not _has_pairs(values, selected, dim):
        return
    shape, strides, word_bytes = tuple(values.shape), values.stride(), values.element_size()
    streaming = (
        shape[0] == 1 and dim == -1 and strides[-1] == 2 and word_bytes in (1, 4) and _streams_single_image(values)
    )
    source, layout, grid = _layout(shape, strides, word_bytes, dim, values.device, streaming)
    launch_flip(source, values, selected, layout, grid)


@torch.library.register_fake(_OP)
def _fake_flip(values: torch.Tensor, selected: torch.Tensor, dim: int) -> None:
    if _has_pairs(values, selected, dim):
        torch.autograd.graph.increment_version(values)


flip_strided_ = torch.ops.albumentationsx.flip_strided_.default
