"""Shared imports for split modules."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, Literal, cast
from warnings import warn

import cv2
import numpy as np
from albucore import clip, convert_dtype, reduce_sum, remap, warp_perspective
from albucore import (
    copy_make_border as albucore_copy_make_border,
)
from albucore import (
    hflip as albucore_hflip,
)
from albucore import (
    resize as albucore_resize,
)
from albucore import (
    vflip as albucore_vflip,
)
from numpy.typing import NDArray

from albumentations.augmentations.utils import angle_2pi_range, handle_empty_array
from albumentations.core.bbox_utils import (
    BBOX_OBB_MIN_COLUMNS,
    bboxes_from_masks,
    bboxes_to_mask,
    denormalize_bboxes,
    mask_to_bboxes,
    masks_from_bboxes,
    normalize_bboxes,
    obb_to_polygons,
    polygons_to_obb,
)
from albumentations.core.type_definitions import (
    NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS,
    NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS,
    NUM_MULTI_CHANNEL_DIMENSIONS,
    REFLECT_BORDER_MODES,
    TILED_BORDER_MODES,
    ArrayT,
)

__all__ = [
    "BBOX_OBB_MIN_COLUMNS",
    "NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS",
    "NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS",
    "NUM_MULTI_CHANNEL_DIMENSIONS",
    "REFLECT_BORDER_MODES",
    "TILED_BORDER_MODES",
    "Any",
    "Literal",
    "Mapping",
    "Sequence",
    "albucore_copy_make_border",
    "albucore_resize",
    "angle_2pi_range",
    "bboxes_from_masks",
    "bboxes_to_mask",
    "cast",
    "clip_if_interpolation_can_overshoot",
    "convert_dtype",
    "cv2",
    "defaultdict",
    "denormalize_bboxes",
    "handle_empty_array",
    "hflip",
    "lru_cache",
    "mask_to_bboxes",
    "masks_from_bboxes",
    "math",
    "normalize_bboxes",
    "np",
    "obb_to_polygons",
    "os",
    "polygons_to_obb",
    "reduce_sum",
    "remap",
    "vflip",
    "warn",
    "warp_perspective",
]


_RANGE_OVERSHOOT_INTERPOLATIONS = frozenset({cv2.INTER_CUBIC, cv2.INTER_LANCZOS4})


def hflip(img: ArrayT) -> ArrayT:
    """Mirror a NumPy image or mask while preserving an omitted channel axis."""
    if img.ndim == 2:
        return cast("ArrayT", albucore_hflip(img[..., None])[..., 0])
    return albucore_hflip(img)


def vflip(img: ArrayT) -> ArrayT:
    """Reverse NumPy image or mask rows while preserving an omitted channel axis."""
    if img.ndim == 2:
        return cast("ArrayT", albucore_vflip(img[..., None])[..., 0])
    return albucore_vflip(img)


def clip_if_interpolation_can_overshoot(
    image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    interpolation: int,
    *,
    source: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Clip new floating samples after cubic or Lanczos interpolation to [0, 1].
    Pass the original source to leave unresampled identity and shared-storage views untouched.
    Use it for images, not masks.
    """
    is_half = image.dtype.type is np.float16
    if interpolation not in _RANGE_OVERSHOOT_INTERPOLATIONS or not (is_half or image.dtype == np.float32):
        return image
    if image is source or (source is not None and np.shares_memory(image, source)):
        return image
    if not image.flags.writeable:
        image = image.copy()
    if is_half and not image.dtype.isnative:
        return np.clip(image, 0.0, 1.0, out=image, dtype=np.float32, casting="unsafe")
    return clip(image, out=image)


def border_tile_period(image_shape: tuple[int, int], border_mode: int) -> tuple[int, int]:
    """Return the (vertical, horizontal) distance between neighboring border copies of an image. REFLECT_101 does not
    repeat edge pixels, so neighbors share them. A one-pixel axis has nothing to share.
    """
    rows, cols = image_shape[:2]
    if border_mode != cv2.BORDER_REFLECT_101:
        return rows, cols
    return max(rows - 1, 1), max(cols - 1, 1)


def border_tile_code(row_offset: int, col_offset: int) -> int:
    """Number a border tile by its offset from the source image, giving the source image 0. The number does not depend
    on the grid size, so boxes, keypoints and masks of one copy agree.
    """
    row = 2 * row_offset if row_offset >= 0 else -2 * row_offset - 1
    col = 2 * col_offset if col_offset >= 0 else -2 * col_offset - 1
    return row * row + row + col if row >= col else col * col + row


def border_tile_offsets(code: int) -> tuple[int, int]:
    """Return the (row, column) offset of a tile numbered by `border_tile_code`."""
    side = math.isqrt(code)
    rest = code - side * side
    row, col = (rest, side) if rest < side else (side, rest - side)
    return (-(row + 1) // 2 if row % 2 else row // 2), (-(col + 1) // 2 if col % 2 else col // 2)


def mark_border_copy_ids(copies: np.ndarray, row_offset: int, col_offset: int, id_stride: int) -> None:
    """Give the rows of one border copy their own negative instance IDs in the last column, in place."""
    if id_stride and (row_offset or col_offset):
        copies[:, -1] = -(border_tile_code(row_offset, col_offset) * id_stride + copies[:, -1] + 1)
