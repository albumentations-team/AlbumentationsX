"""Optional Triton kernel for in-place flips of contiguous CUDA raster batches."""

from importlib import import_module
from math import prod
from typing import Any

import torch

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")
_BLOCK_SIZE = 512
_LARGE_GRID_PAIRS = 2**24
_MAX_GRID_X = 2**31 - 1
_MAX_GRID_YZ = 65535
# Swaps do no arithmetic. One dtype per word width keeps uint8 and float32 in their native representation.
_WORD_DTYPES = {1: torch.uint8, 2: torch.int16, 4: torch.float32, 8: torch.int64}


@triton.jit(do_not_specialize=["batch", "planes", "height", "width", "row_shift"])
def _swap_pairs(
    data: tl.tensor,
    selected: tl.tensor,
    batch: tl.tensor,
    planes: tl.tensor,
    height: tl.tensor,
    width: tl.tensor,
    row_shift: tl.tensor,
    horizontal: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    plane = tl.program_id(1).to(tl.uint32) + tl.program_id(2).to(tl.uint32) * tl.num_programs(1)
    sample = plane // tl.cast(planes, tl.uint32)
    if tl.load(selected + sample.to(tl.int64), mask=sample < batch, other=0):
        # Power-of-two row slots let lanes find their pixel using shifts for any runtime resolution.
        slot = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size)
        row = slot >> row_shift
        col = slot - (row << row_shift)
        if horizontal:
            valid = (row < height) & (col < width // 2)
            partner = row * width + (width - 1 - col)
        else:
            valid = (row < height // 2) & (col < width)
            partner = (height - 1 - row) * width + col
        raster = data + plane.to(tl.int64) * height * width
        first = row * width + col
        left = tl.load(raster + first, mask=valid, other=0)
        right = tl.load(raster + partner, mask=valid, other=0)
        tl.store(raster + first, right, mask=valid)
        tl.store(raster + partner, left, mask=valid)


def try_flip(values: torch.Tensor, selected: torch.Tensor, dim: int) -> bool:
    """Return False for unsupported grids or unbacked tensors. Propagate errors from the kernel launch."""
    batch, *middle, height, width = values.shape
    planes = prod(middle)
    horizontal = dim == -1
    rows, cols = (height, width // 2) if horizontal else (height // 2, width)
    total_planes = batch * planes
    block_size = 2048 if total_planes * rows * cols >= _LARGE_GRID_PAIRS and width % 32 == 0 else _BLOCK_SIZE
    row_shift = (cols - 1).bit_length()
    tiles = triton.cdiv(rows << row_shift, block_size)
    grid_y = min(total_planes, _MAX_GRID_YZ)
    grid_z = triton.cdiv(total_planes, grid_y)
    if tiles > _MAX_GRID_X or grid_z > _MAX_GRID_YZ:
        return False
    word_dtype = _WORD_DTYPES[values.element_size()]
    words = values if values.dtype == word_dtype else values.view(word_dtype)
    if not words.data_ptr() or not selected.data_ptr():
        return False
    with torch.cuda.device(values.device):
        try:
            _swap_pairs[tiles, grid_y, grid_z](
                words, selected, batch, planes, height, width, row_shift, horizontal, block_size
            )
        finally:
            # A launch hook can raise after writes have been enqueued.
            torch.autograd.graph.increment_version(values)
    return True
