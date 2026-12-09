"""Optimized pixel and blur kernels must match small reference versions of the behaviour they replaced."""

import cv2
import numpy as np
import pytest

from albumentations.augmentations.pixel import functional as fpixel

SHAPES = [(1, 1), (1, 7), (4, 1), (4, 3), (37, 53)]


def _image(shape: tuple[int, ...], dtype: type, seed: int = 137) -> np.ndarray:
    image = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    return image if dtype is np.uint8 else (image / 255).astype(dtype)


def _assert_identical(result: np.ndarray, expected: np.ndarray) -> None:
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


def _reference_hsv(image: np.ndarray, hue_shift: float, sat_shift: float, val_shift: float) -> np.ndarray:
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    if hue_shift != 0:
        hue = np.mod(hue.astype(np.int16) + hue_shift, 180).astype(np.uint8)
    shifted_sat = np.clip(sat.astype(np.int32) + int(sat_shift), 0, 255).astype(np.uint8)
    shifted_sat[sat == 0] = 0
    val = np.clip(val.astype(np.int32) + int(val_shift), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((hue, shifted_sat, val)).reshape(image.shape), cv2.COLOR_HSV2RGB).reshape(image.shape)


@pytest.mark.parametrize("shape", [*SHAPES, (300, 301)])
@pytest.mark.parametrize(
    "shifts",
    [(7.3, -12.7, 9.4), (-200.5, 400.0, -300.0), (5.0, 0.0, 0.0), (0.0, 30.0, 0.0), (0.0, 0.0, -20.0)],
)
def test_shift_hsv(shape: tuple[int, int], shifts: tuple[float, float, float]) -> None:
    image = _image((*shape, 3), np.uint8)
    image[: shape[0] // 2] = image[: shape[0] // 2, :, :1]  # gray pixels keep zero saturation

    _assert_identical(fpixel.shift_hsv(image, *shifts), _reference_hsv(image, *shifts))
    _assert_identical(fpixel.shift_hsv(image[::-1, ::-1], *shifts), _reference_hsv(image[::-1, ::-1], *shifts))


@pytest.mark.parametrize("factor", [-0.5, -0.013, 0.13, 0.5])
def test_adjust_hue_uint8(factor: float) -> None:
    image = _image((37, 53, 3), np.uint8)

    _assert_identical(fpixel.adjust_hue_torchvision(image, factor), _reference_hsv(image, 180 * factor, 0, 0))
