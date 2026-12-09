"""Optimized pixel and blur kernels must match small reference versions of the behaviour they replaced."""

import random
from math import cos, radians, sin

import cv2
import numpy as np
import pytest
from albucore import multiply

import albumentations as A
from albumentations.augmentations.blur import functional as fblur
from albumentations.augmentations.pixel import functional as fpixel
from albumentations.augmentations.pixel._functional_sharpness import _get_planckian_coeffs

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


@pytest.mark.parametrize("shape", [(37, 53, 3), (1, 1, 3), (2, 5, 7, 3), (0, 5, 7, 3)])
@pytest.mark.parametrize(("temperature", "mode"), [(3000, "blackbody"), (4321, "cied"), (15000, "blackbody")])
def test_planckian_jitter_uint8(shape: tuple[int, ...], temperature: int, mode: str) -> None:
    image = _image(shape, np.uint8)
    red, blue = _get_planckian_coeffs(mode, temperature)
    expected = image.copy()
    for channel, multiplier in ((0, red), (2, blue)):
        multiply(expected[..., channel : channel + 1], multiplier, out=expected[..., channel : channel + 1])

    result = fpixel.planckian_jitter(image, temperature, mode)

    _assert_identical(result, expected)
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize("threshold", [-0.1, 0.0, 0.5, 128 / 255, 0.7301, 1.0, 1.1])
def test_solarize_uint8(threshold: float) -> None:
    image = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)

    expected = np.where(image >= threshold * 255, 255 - image, image)

    _assert_identical(fpixel.solarize(image, threshold), expected)


@pytest.mark.parametrize("brightness_first", [True, False])
@pytest.mark.parametrize("channels", [1, 3, 5])
def test_brightness_contrast_uint8(brightness_first: bool, channels: int) -> None:
    image = _image((37, 53, channels), np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if channels == 3 else image
    mean = float(np.mean(gray, dtype=np.float64)) / 255
    for brightness, contrast in np.random.default_rng(137).uniform(0, 3, (20, 2)):
        mean_at_contrast = float(np.clip(mean * brightness, 0, 1)) if brightness_first else mean
        offset = mean_at_contrast * 255.0 * (1.0 - contrast)
        table = np.arange(256, dtype=np.float32)
        if brightness_first:
            table = np.clip(np.clip(table * brightness, 0, 255) * contrast + offset, 0, 255)
        else:
            table = np.clip(np.floor(np.clip(table * contrast + offset, 0, 255)) * brightness, 0, 255)

        result = fpixel.apply_brightness_contrast_torchvision(image, brightness, contrast, brightness_first)

        _assert_identical(result, table.astype(np.uint8)[image])


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5, 300])
@pytest.mark.parametrize("shape", [*SHAPES, (0, 5)])
def test_to_gray_max_and_average(dtype: type, channels: int, shape: tuple[int, int]) -> None:
    image = _image((*shape, channels), dtype)
    flipped = image[::-1, ::-1]

    for source in (image, flipped):
        _assert_identical(fpixel.to_gray_max(source), np.max(source, axis=-1, keepdims=True))
        expected_average = np.mean(source, axis=-1, keepdims=True, dtype=np.float64).astype(dtype)
        if dtype is np.uint8:
            _assert_identical(fpixel.to_gray_average(source), expected_average)
        else:
            np.testing.assert_allclose(fpixel.to_gray_average(source), expected_average, atol=1e-3)


def _reference_glass_blur(image: np.ndarray, sigma: float, max_delta: int, dxy: np.ndarray) -> np.ndarray:
    working = image.astype(np.float32) if image.dtype == np.float16 else image.copy()
    blurred = cv2.GaussianBlur(working, sigmaX=sigma, ksize=(0, 0)).reshape(image.shape)
    width = image.shape[1]
    pixels = blurred.reshape(-1, image.shape[-1])
    rows = np.arange(image.shape[0] - max_delta, max_delta, -1)
    columns = np.arange(width - max_delta, max_delta, -1)
    source = np.tile(rows, len(columns)) * width + np.repeat(columns, len(rows))
    for step in range(dxy.shape[1]):
        target = source + dxy[:, step, 0] * width + dxy[:, step, 1]
        values = pixels[source]
        pixels[source] = pixels[target]
        pixels[target] = values
    return cv2.GaussianBlur(blurred, sigmaX=sigma, ksize=(0, 0)).reshape(image.shape).astype(image.dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 4, 7, 128])
@pytest.mark.parametrize("shape", [(8, 8), (9, 30), (40, 33)])
def test_glass_blur_fast(dtype: type, channels: int, shape: tuple[int, int]) -> None:
    image = _image((*shape, channels), dtype)
    swappable = max(shape[0] - 8, 0) * max(shape[1] - 8, 0)
    dxy = np.random.default_rng(137).integers(-4, 4, (swappable, 2, 2))

    result = fblur.glass_blur(image, 0.7, 4, 2, dxy, "fast")

    _assert_identical(result, _reference_glass_blur(image, 0.7, 4, dxy))


@pytest.mark.parametrize("mode", ["fast", "exact"])
def test_glass_blur_direct_call_without_channel_axis(mode: str) -> None:
    image = _image((17, 13, 1), np.uint8)
    dxy = np.random.default_rng(137).integers(-4, 4, (45, 2, 2))

    result = fblur.glass_blur(image[..., 0], 0.7, 4, 2, dxy, mode)

    _assert_identical(result, fblur.glass_blur(image, 0.7, 4, 2, dxy, mode)[..., 0])


def _reference_motion_kernel(size: int, angle: float, direction: float, shifted: bool, seed: int) -> np.ndarray:
    half = size // 2
    start = -half * (1 - max(direction, 0))
    end = half * (1 - max(-direction, 0))
    steps = np.linspace(start, end, size)
    x = half + cos(radians(angle)) * steps
    y = half + sin(radians(angle)) * steps
    if shifted:
        state = random.Random(seed)
        x += state.uniform(-1, 1) * half / 2
        y += state.uniform(-1, 1) * half / 2
    kernel = np.zeros((size, size), dtype=np.float32)
    for row, column in zip(np.clip(np.round(y), 0, size - 1), np.clip(np.round(x), 0, size - 1), strict=True):
        kernel[int(row), int(column)] = 1
    return kernel


@pytest.mark.parametrize("size", [3, 5, 7, 31])
@pytest.mark.parametrize("shifted", [False, True])
def test_motion_kernel(size: int, shifted: bool) -> None:
    generator = np.random.default_rng(137)
    for seed in range(100):
        angle = float(generator.uniform(-360, 360))
        direction = float(generator.uniform(-1, 1))

        result = fblur.create_motion_kernel(size, angle, direction, shifted, random.Random(seed))

        _assert_identical(result, _reference_motion_kernel(size, angle, direction, shifted, seed))


@pytest.mark.parametrize("channels", [1, 2, 3, 4, 128, 129])
@pytest.mark.parametrize("spatial", [*SHAPES, (3, 4, 5), (2, 3, 4, 5), (0, 4, 5)])
def test_shared_channel_drop_mask(spatial: tuple[int, ...], channels: int) -> None:
    expected = np.repeat((np.random.default_rng(137).random(spatial) < 0.5)[..., None], channels, axis=-1)

    result = fpixel.get_drop_mask((*spatial, channels), False, 0.5, np.random.default_rng(137))

    _assert_identical(result, expected)


@pytest.mark.parametrize("spatial", [(4, 5), (2, 4, 5), (2, 2, 4, 5)])
def test_drop_values_cover_the_last_axis(spatial: tuple[int, ...]) -> None:
    array = np.zeros((*spatial, 3), dtype=np.uint8)

    result = fpixel.prepare_drop_values(array, (1, 2, 3), np.random.default_rng(137))

    _assert_identical(result, np.broadcast_to(np.array((1, 2, 3), dtype=np.uint8), array.shape))


@pytest.mark.parametrize("per_channel", [False, True])
def test_tone_curve_points_stay_in_range(monkeypatch: pytest.MonkeyPatch, per_channel: bool) -> None:
    points = []

    def record(img: np.ndarray, low_y: float | np.ndarray, high_y: float | np.ndarray, num_channels: int) -> np.ndarray:
        points.extend((low_y, high_y))
        return img

    monkeypatch.setattr(fpixel, "move_tone_curve", record)
    pipeline = A.Compose([A.RandomToneCurve(scale=1, per_channel=per_channel, p=1)], seed=137)
    for _ in range(50):
        pipeline(image=_image((8, 8, 3), np.uint8))

    values = np.array(points)
    assert values.min() == 0
    assert values.max() == 1


@pytest.mark.parametrize("sampling_method", ["uniform", "gaussian"])
def test_planckian_temperature_stays_in_range(sampling_method: str) -> None:
    transform = A.PlanckianJitter(sampling_method=sampling_method, p=1)
    pipeline = A.Compose([transform], save_applied_params=True, seed=137)
    low, high = transform.temperature_range
    for _ in range(50):
        params = pipeline(image=_image((8, 8, 3), np.uint8))["applied_transforms"][0][1]
        assert low <= params["temperature_range"][0] <= high


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [128, 129, 200])
@pytest.mark.parametrize("per_channel", [False, True])
def test_pixel_dropout_above_opencv_channel_limit(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type,
    channels: int,
    per_channel: bool,
) -> None:
    image = _image((16, 24, channels), dtype)
    masks = []
    get_drop_mask = fpixel.get_drop_mask

    def record(*args: object) -> np.ndarray:
        masks.append(get_drop_mask(*args))
        return masks[-1]

    monkeypatch.setattr(fpixel, "get_drop_mask", record)
    transform = A.Compose([A.PixelDropout(dropout_prob=0.5, per_channel=per_channel, drop_value=0, p=1)], seed=137)

    result = transform(image=image)["image"]

    assert masks[0].any()
    assert not masks[0].all()
    _assert_identical(result, np.where(masks[0], 0, image).astype(dtype))
