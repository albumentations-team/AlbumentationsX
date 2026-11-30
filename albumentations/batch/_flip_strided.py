"""Predicated in-place swaps for strided CUDA and ROCm tensors."""

import ctypes
from functools import lru_cache
from math import prod

import torch

from ._flip_rtc import launch_flip

_BLOCK_SIZE = 256
_MAX_GRID_DIM = 65535
_SOURCE = """
using Offset = unsigned long long;
constexpr int axes = AXIS_COUNT;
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

extern "C" __global__ void flip_pairs(void* data, const unsigned char* selected, const Layout layout) {
    const Offset start = static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x;
    const Offset step = static_cast<Offset>(gridDim.x) * blockDim.x;
    for (Offset sample = blockIdx.y; sample < layout.batch; sample += gridDim.y) {
        if (!selected[sample]) continue;
        const Offset base = sample * layout.batch_stride;
        for (Offset pair = start; pair < layout.pairs; pair += step) {
            if (layout.pairs <= 0xffffffffULL)
                swap_pair(data, layout, base, static_cast<unsigned int>(pair));
            else
                swap_pair(data, layout, base, pair);
        }
    }
}
"""


@lru_cache(maxsize=64)
def _layout_type(axes: int) -> tuple[str, type[ctypes.Structure]]:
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

    return _SOURCE.replace("AXIS_COUNT", str(axes)), Layout


@lru_cache(maxsize=128)
def _layout(
    shape: tuple[int, ...], strides: tuple[int, ...], word_bytes: int, dim: int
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
    source, layout_type = _layout_type(len(sizes))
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
    grid = (min((pairs + _BLOCK_SIZE - 1) // _BLOCK_SIZE, _MAX_GRID_DIM), min(shape[0], _MAX_GRID_DIM), 1)
    return source, layout, grid


_OP = "albumentationsx::flip_strided_"
torch.library.define(_OP, "(Tensor(a!) values, Tensor selected, int dim) -> ()")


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
    source, layout, grid = _layout(tuple(values.shape), values.stride(), values.element_size(), dim)
    launch_flip(source, values, selected, layout, grid)


@torch.library.register_fake(_OP)
def _fake_flip(values: torch.Tensor, selected: torch.Tensor, dim: int) -> None:
    if _has_pairs(values, selected, dim):
        torch.autograd.graph.increment_version(values)


flip_strided_ = torch.ops.albumentationsx.flip_strided_.default
