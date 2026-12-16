"""C-order copies of NumPy views: mirrored and transposed pixels use block kernels, the rest NumPy's row copy."""

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

_OPENCV_DTYPES = frozenset(
    np.dtype(name)
    for name in ("bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "float16", "float32", "float64")
)
# Bytes per pixel (channels times item size) where the OpenCV kernel beats NumPy. `cv2.transpose` accepts only its
# specialized sizes; `cv2.flip` also has a generic loop that wins up to 16 bytes. Other mirrors use `np.take`.
_TRANSPOSE_PIXEL_BYTES = frozenset((1, 2, 3, 4, 6, 8, 12, 16, 24, 32))
_MIRROR_PIXEL_BYTES = frozenset((*range(1, 17), 24, 32))


def c_order_copy(array: NDArray[Any]) -> NDArray[Any]:
    """Return a C-contiguous copy of a non-C-contiguous `(..., H, W, C)` or `(H, W)` array, equal to
    `np.ascontiguousarray(array)` in shape, dtype, and values.
    """
    copy = _block_copy(array)
    return np.ascontiguousarray(array) if copy is None else copy.reshape(array.shape)


def _block_copy(array: NDArray[Any]) -> NDArray[Any] | None:
    """Copy reversed or transposed pixels with a block kernel, or return None where NumPy's row copy is the route."""
    plane_steps = array.strides[-3:] if array.ndim > 2 else array.strides
    # Crops and row-reversed views step forward through pixels inside each row, where NumPy copies whole rows.
    row_wise = len(plane_steps) < 2 or 0 < plane_steps[1] <= abs(plane_steps[0])
    if row_wise or not (array.size and array.flags.aligned and array.dtype.isnative):
        return None

    pixels = array if array.ndim > 2 else array[..., None]
    pixel_bytes = pixels.shape[-1] * array.itemsize
    row_step, pixel_step, channel_step = pixels.strides[-3:]
    if pixels.shape[-1] > 1 and channel_step != array.itemsize:
        return None
    if pixel_step == -pixel_bytes:
        return _mirrored_copy(pixels, rows_reversed=row_step < 0)
    if abs(row_step) == pixel_bytes and pixel_bytes in _TRANSPOSE_PIXEL_BYTES and array.dtype in _OPENCV_DTYPES:
        return _transposed_copy(pixels)
    return None


def _mirrored_copy(pixels: NDArray[Any], *, rows_reversed: bool) -> NDArray[Any] | None:
    # With rows reversed too (a 180 degree rotation), each plane mirrors as one row of H * W pixels.
    source = pixels[..., ::-1, ::-1, :] if rows_reversed else pixels[..., ::-1, :]
    if not source.flags.c_contiguous:
        return None
    width = pixels.shape[-2] * (pixels.shape[-3] if rows_reversed else 1)
    planes = source.reshape(-1, width, pixels.shape[-1])
    if pixels.shape[-1] * pixels.itemsize in _MIRROR_PIXEL_BYTES and pixels.dtype in _OPENCV_DTYPES:
        return cv2.flip(planes, 1)
    return np.take(planes, np.arange(width - 1, -1, -1), axis=1)


def _transposed_copy(pixels: NDArray[Any]) -> NDArray[Any] | None:
    if pixels.ndim > 3:
        result = np.empty(pixels.shape, dtype=pixels.dtype)
        for index, item in enumerate(pixels):
            result[index] = c_order_copy(item)
        return result
    swapped = pixels.swapaxes(0, 1)
    rows_step, columns_step = (-1 if step < 0 else 1 for step in swapped.strides[:2])
    source = swapped[::rows_step, ::columns_step]
    if not source.flags.c_contiguous:
        return None
    result = cv2.transpose(source)
    if rows_step < 0 or columns_step < 0:
        # Reversed source rows are reversed output columns, and the other way around.
        flip_code = -1 if rows_step == columns_step else int(rows_step < 0)
        cv2.flip(result, flip_code, dst=result)
    return result
