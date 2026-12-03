"""Device-side swaps for batches whose middle axes form a regular sequence of raster planes."""

import ctypes
from functools import lru_cache
from itertools import pairwise
from math import prod

import torch

from ._flip_rtc import THREADS_PER_BLOCK, get_runtime, launch_flip

_WORD_TYPES = {1: "unsigned char", 2: "unsigned short", 4: "unsigned int", 8: "unsigned long long"}
_PAIRS_PER_THREAD = 8
_SOURCE = """
using Word = WORD_TYPE;
using Index = unsigned long long;
struct Layout {
    Index batch_stride, plane_stride, row_stride, col_stride, flag_stride, span;
    unsigned int rows, cols, row_shift;
};
extern "C" __global__ void flip_pairs(Word* pixels, const unsigned char* flags, Layout layout) {
    if (!flags[blockIdx.z * layout.flag_stride]) return;
    Word* plane = pixels + blockIdx.z * layout.batch_stride + blockIdx.y * layout.plane_stride;
    unsigned int slot = blockIdx.x * blockDim.x * PAIRS_PER_THREAD + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < PAIRS_PER_THREAD; ++i, slot += blockDim.x) {
        unsigned int row = slot >> layout.row_shift;
        unsigned int col = slot - (row << layout.row_shift);
        if (row >= layout.rows || col >= layout.cols) continue;
        Index y = row * layout.row_stride, x = col * layout.col_stride;
        Index first = y + x;
        Index other = HORIZONTAL ? y + (layout.span - x) : (layout.span - y) + x;
        Word left = plane[first], right = plane[other];
        plane[first] = right;
        plane[other] = left;
    }
}
"""


class _Layout(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in ("batch_stride", "plane_stride", "row_stride", "col_stride", "flag_stride", "span")
    ] + [("rows", ctypes.c_uint32), ("cols", ctypes.c_uint32), ("row_shift", ctypes.c_uint32)]


@lru_cache(maxsize=128)
def _layout(
    shape: tuple[int, ...], strides: tuple[int, ...], flag_stride: int, word_bytes: int, dim: int
) -> tuple[str, _Layout, tuple[int, int, int]] | None:
    batch, *middle, height, width = shape
    # [B, M, H, W] is a view exactly when the non-singleton middle axes can collapse to one stride.
    axes = [(size, stride) for size, stride in zip(middle, strides[1:-2], strict=True) if size > 1]
    if any(
        outer_stride != inner_size * inner_stride for (_, outer_stride), (inner_size, inner_stride) in pairwise(axes)
    ):
        return None
    rows, cols = (height, width // 2) if dim == -1 else (height // 2, width)
    shift = (cols - 1).bit_length()
    block_pairs = THREADS_PER_BLOCK * _PAIRS_PER_THREAD
    slots = rows << shift
    grid = ((slots + block_pairs - 1) // block_pairs, prod(middle), batch)
    if slots >= 2**32 or max(grid[1:]) >= 2**16:
        return None
    plane_stride = axes[-1][1] if axes else 0
    span = (shape[dim] - 1) * strides[dim]
    layout = _Layout(strides[0], plane_stride, *strides[-2:], flag_stride, span, rows, cols, shift)
    source = _SOURCE.replace("WORD_TYPE", _WORD_TYPES[word_bytes]).replace("HORIZONTAL", str(int(dim == -1)))
    return source.replace("PAIRS_PER_THREAD", str(_PAIRS_PER_THREAD)), layout, grid


def try_flip(values: torch.Tensor, selected: torch.Tensor, dim: int) -> bool:
    """Launch one in-place kernel on the current stream when the raster can be grouped into planes."""
    runtime = get_runtime(values.device)
    if runtime is None:
        return False
    launch = _layout(values.shape, values.stride(), selected.stride(0), values.element_size(), dim)
    if launch is None:
        return False
    source, layout, grid = launch
    launch_flip(source, values, selected, layout, grid, runtime)
    return True
