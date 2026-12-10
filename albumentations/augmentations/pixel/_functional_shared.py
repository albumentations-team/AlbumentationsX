"""Shared imports for split modules."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Literal
from warnings import warn

import cv2
import numpy as np
from albucore import (
    MAX_VALUES_BY_DTYPE,
    add,
    add_weighted,
    apply_uint8_lut,
    clip,
    convert_dtype,
    get_num_channels,
    get_opencv_max_channels,
    is_grayscale_image,
    is_rgb_image,
    maybe_process_in_chunks,
    mean,
    multiply,
    multiply_add,
    normalize_per_image,
    power,
    reduce_sum,
    remap,
    std,
)
from numpy.typing import NDArray

import albumentations.augmentations.geometric.functional as fgeometric
from albumentations.augmentations.utils import (
    PCA,
    non_rgb_error,
)
from albumentations.core.type_definitions import (
    MONO_CHANNEL_DIMENSIONS,
    NUM_MULTI_CHANNEL_DIMENSIONS,
    NUM_RGB_CHANNELS,
    ImageFloat32,
    ImageUInt8,
)

MULTICHANNEL_LUT_MEDIUM_IMAGE_PIXELS = 512 * 512
MULTICHANNEL_LUT_LARGE_IMAGE_PIXELS = 1024 * 1024
OPENCV_MAX_CHANNELS = get_opencv_max_channels()


def apply_cv2_filter(process_fn: Callable[..., np.ndarray], img: np.ndarray, **kwargs: Any) -> np.ndarray:
    """Call an OpenCV filter on `img`, splitting channels only above OpenCV's channel limit."""
    if img.ndim > 2 and img.shape[-1] > OPENCV_MAX_CHANNELS:
        return maybe_process_in_chunks(process_fn, **kwargs)(img)
    return process_fn(img, **kwargs)


def to_uint8_working_image(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
) -> tuple[ImageUInt8, np.dtype]:
    return convert_dtype(img, np.uint8), img.dtype


def restore_uint8_working_image(
    img: ImageUInt8, input_dtype: np.dtype
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    return convert_dtype(img, input_dtype)


def apply_hsv_shift(hsv: ImageUInt8, hue_shift: float, sat_shift: float, val_shift: float) -> None:
    """Shift a uint8 HSV image in place with one interleaved lookup. Zero-saturation pixels stay gray."""
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1, 1)
    hue = np.mod(ramp.astype(np.int16) + hue_shift, 180).astype(np.uint8)
    lut = np.concatenate((hue, add(ramp, sat_shift), add(ramp, val_shift)), axis=-1)
    lut[0, 0, 1] = 0
    apply_uint8_lut(hsv, lut, out=hsv)


__all__ = [
    "MAX_VALUES_BY_DTYPE",
    "MONO_CHANNEL_DIMENSIONS",
    "MULTICHANNEL_LUT_LARGE_IMAGE_PIXELS",
    "MULTICHANNEL_LUT_MEDIUM_IMAGE_PIXELS",
    "NUM_MULTI_CHANNEL_DIMENSIONS",
    "NUM_RGB_CHANNELS",
    "OPENCV_MAX_CHANNELS",
    "PCA",
    "Any",
    "ImageFloat32",
    "ImageUInt8",
    "Literal",
    "Sequence",
    "add",
    "add_weighted",
    "apply_cv2_filter",
    "apply_hsv_shift",
    "apply_uint8_lut",
    "clip",
    "convert_dtype",
    "cv2",
    "fgeometric",
    "get_num_channels",
    "is_grayscale_image",
    "is_rgb_image",
    "lru_cache",
    "math",
    "maybe_process_in_chunks",
    "mean",
    "multiply",
    "multiply_add",
    "non_rgb_error",
    "normalize_per_image",
    "np",
    "power",
    "random",
    "reduce_sum",
    "remap",
    "restore_uint8_working_image",
    "std",
    "to_uint8_working_image",
    "warn",
]
