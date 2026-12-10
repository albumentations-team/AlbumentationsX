import json
import warnings
from itertools import product
from typing import Any

import cv2
import numpy as np
import pytest
from albucore.filter3d import gaussian_blur3d
from PIL import Image, ImageFilter

import albumentations as A
from albumentations.augmentations.blur import functional as fblur
from albumentations.augmentations.pixel import functional as fpixel
from albumentations.core.transforms_interface import BasicTransform
from tests.conftest import UINT8_IMAGES


@pytest.mark.parametrize("aug", [A.Blur, A.MedianBlur, A.MotionBlur])
@pytest.mark.parametrize(
    "blur_range_input, blur_range_used",
    [[(3, 3), (3, 3)], [(13, 13), (13, 13)]],
)
@pytest.mark.parametrize("image", UINT8_IMAGES)
def test_blur_kernel_generation(
    image: np.ndarray,
    aug: BasicTransform,
    blur_range_input: tuple[int, int],
    blur_range_used: tuple[int, int],
) -> None:
    aug = aug(blur_range=blur_range_input, p=1)

    assert aug.blur_range == blur_range_used
    aug(image=image)["image"]


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(np.uint8, 137), (np.float16, 0.375), (np.float32, 0.375)],
)
def test_box_blur_compose_preserves_singleton_channel(dtype: np.dtype, value: float) -> None:
    image = np.full((17, 13, 1), value, dtype=dtype)
    original = image.copy()
    transform = A.Compose([A.Blur(blur_range=(3, 3), p=1.0)], seed=137)

    result = transform(image=image)["image"]

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, image)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("val_uint8", [0, 1, 128, 255])
def test_glass_blur_float_uint8_diff_less_than_two(val_uint8: list[int]) -> None:
    x_uint8 = np.zeros((5, 5, 1)).astype(np.uint8)
    x_uint8[2, 2] = val_uint8

    x_float32 = np.zeros((5, 5, 1)).astype(np.float32)
    x_float32[2, 2] = val_uint8 / 255.0

    glassblur = A.GlassBlur(p=1, max_delta=1)
    glassblur.random_generator = np.random.default_rng(0)

    blur_uint8 = glassblur(image=x_uint8)["image"]
    glassblur.random_generator = np.random.default_rng(0)

    blur_float32 = glassblur(image=x_float32)["image"]

    # Before comparison, rescale the blur_float32 to [0, 255]
    diff = np.abs(blur_uint8 - blur_float32 * 255)

    # The difference between the results of float32 and uint8 will be at most 2.
    assert np.all(diff <= 2.0)


def _glass_blur_fast_reference(image: np.ndarray, sigma: float, max_delta: int, iterations: int, dxy: np.ndarray):
    blurred = cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=sigma).reshape(image.shape)
    swap_image = blurred[..., 0] if image.shape[-1] == 1 else blurred
    hs = np.arange(image.shape[0] - max_delta, max_delta, -1)
    ws = np.arange(image.shape[1] - max_delta, max_delta, -1)
    h = np.tile(hs, ws.shape[0])
    w = np.repeat(ws, hs.shape[0])
    for i in range(iterations):
        dy = dxy[:, i, 0]
        dx = dxy[:, i, 1]
        swap_image[h, w], swap_image[h + dy, w + dx] = swap_image[h + dy, w + dx], swap_image[h, w]
    return cv2.GaussianBlur(blurred, ksize=(0, 0), sigmaX=sigma).reshape(image.shape)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5])
def test_glass_blur_fast_matches_two_axis_swap_reference(dtype: np.dtype, channels: int) -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (41, 37, channels), dtype=np.uint8)
    if dtype is np.float32:
        image = image.astype(np.float32) / 255
    sigma, max_delta, iterations = 0.7, 3, 3
    num_swaps = len(range(41 - max_delta, max_delta, -1)) * len(range(37 - max_delta, max_delta, -1))
    # Narrow offsets make many swaps share destinations, which pins the write order.
    dxy = rng.integers(-max_delta, max_delta, size=(num_swaps, iterations, 2))

    result = fblur.glass_blur(image, sigma, max_delta, iterations, dxy, "fast")

    np.testing.assert_array_equal(result, _glass_blur_fast_reference(image, sigma, max_delta, iterations, dxy))


def _glass_blur_exact_reference(image: np.ndarray, sigma: float, max_delta: int, iterations: int, dxy: np.ndarray):
    blurred = cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=sigma).reshape(image.shape)
    positions = list(
        product(
            range(image.shape[0] - max_delta, max_delta, -1),
            range(image.shape[1] - max_delta, max_delta, -1),
        ),
    )
    for index, (i, (h, w)) in enumerate(product(range(iterations), positions)):
        dy, dx = dxy[index % len(dxy), i]
        blurred[[h, h + dy], [w, w + dx]] = blurred[[h + dy, h], [w + dx, w]]
    return cv2.GaussianBlur(blurred, ksize=(0, 0), sigmaX=sigma).reshape(image.shape)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5, 128])
@pytest.mark.parametrize("dxy_length", [1, None])
def test_glass_blur_exact_swaps_whole_pixels(dtype: np.dtype, channels: int, dxy_length: int | None) -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (21, 17, channels), dtype=np.uint8)
    if dtype is np.float32:
        image = image.astype(np.float32) / 255
    sigma, max_delta, iterations = 0.7, 3, 3
    swap_count = (21 - 2 * max_delta) * (17 - 2 * max_delta)
    dxy = rng.integers(-max_delta, max_delta, size=(dxy_length or swap_count, iterations, 2))

    result = fblur.glass_blur(image, sigma, max_delta, iterations, dxy, "exact")

    np.testing.assert_array_equal(result, _glass_blur_exact_reference(image, sigma, max_delta, iterations, dxy))


def test_glass_blur_rejects_zero_sigma_at_construction() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        A.GlassBlur(sigma=0)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("mode", ["fast", "exact"])
def test_glass_blur_compose_preserves_singleton_channel(dtype: np.dtype, mode: str) -> None:
    rng = np.random.default_rng(137)
    if dtype is np.uint8:
        image = rng.integers(0, 256, (17, 13, 1), dtype=np.uint8)
    else:
        image = rng.random((17, 13, 1), dtype=np.float32).astype(dtype)
    original = image.copy()
    transform = A.Compose(
        [A.GlassBlur(sigma=0.7, max_delta=1, iterations=2, mode=mode, p=1.0)],
        seed=137,
    )
    repeated = A.Compose(
        [A.GlassBlur(sigma=0.7, max_delta=1, iterations=2, mode=mode, p=1.0)],
        seed=137,
    )

    result = transform(image=image)["image"]

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, repeated(image=image)["image"])
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("mode", ["fast", "exact"])
@pytest.mark.parametrize(
    ("shape", "max_delta"),
    [
        ((7, 5, 3), 4),
        ((10, 3, 3), 4),
        ((3, 10, 1), 4),
        ((8, 8, 3), 4),
        ((40, 4, 3), 2),
        ((1, 1, 1), 1),
    ],
)
def test_glass_blur_without_swappable_pixels_returns_double_blur(
    shape: tuple[int, int, int],
    max_delta: int,
    mode: str,
    dtype: np.dtype,
) -> None:
    rng = np.random.default_rng(716)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    if dtype is np.float32:
        image = image.astype(np.float32) / 255
    sigma = 0.7
    transform = A.Compose([A.GlassBlur(sigma=sigma, max_delta=max_delta, iterations=2, mode=mode, p=1.0)], seed=716)

    result = transform(image=image)["image"]

    once = cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=sigma).reshape(shape)
    expected = cv2.GaussianBlur(once, ksize=(0, 0), sigmaX=sigma).reshape(shape)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("val_uint8", [0, 1, 128, 255])
def test_advanced_blur_float_uint8_diff_less_than_two(val_uint8: list[int]) -> None:
    x_uint8 = np.zeros((5, 5, 1)).astype(np.uint8)
    x_uint8[2, 2] = val_uint8

    x_float32 = np.zeros((5, 5, 1)).astype(np.float32)
    x_float32[2, 2] = val_uint8 / 255.0

    adv_blur = A.AdvancedBlur(blur_range=(3, 5), p=1)
    adv_blur.set_random_seed(0)

    adv_blur_uint8 = adv_blur(image=x_uint8)["image"]

    adv_blur.set_random_seed(0)
    adv_blur_float32 = adv_blur(image=x_float32)["image"]

    # Before comparison, rescale the adv_blur_float32 to [0, 255]
    diff = np.abs(adv_blur_uint8 - adv_blur_float32 * 255)

    # The difference between the results of float32 and uint8 will be at most 2.
    assert np.all(diff <= 2.0)


@pytest.mark.parametrize(
    "params",
    [
        {"sigma_x_range": (0.0, 1.0), "sigma_y_range": (0.0, 1.0)},
        {"beta_range": (0.1, 0.9)},
        {"beta_range": (1.1, 8.0)},
    ],
)
def test_advanced_blur_raises_on_incorrect_params(
    params: dict[str, list[float]],
) -> None:
    with pytest.raises(ValueError):
        A.AdvancedBlur(**params)


class MockValidationInfo:
    def __init__(self, field_name: str):
        self.field_name = field_name


@pytest.mark.parametrize(
    ["value", "min_value", "expected", "warning_messages"],
    [
        # Basic valid cases - no warnings
        ((3, 5), 3, (3, 5), []),
        ((0, 3), 0, (0, 3), []),
        # Adjust values below min_value
        (
            (1, 2),
            3,
            (3, 3),
            [
                "test_field: Invalid kernel size range (1, 2). Values less than 3 are not allowed. Range automatically adjusted to (3, 3).",
            ],
        ),
        # Adjust values below min_value (with automatic odd adjustment)
        (
            (-1, 4),
            0,
            (0, 5),
            [
                "test_field: Non-zero kernel sizes must be odd. Range (0, 4) automatically adjusted to (0, 5)",
                (
                    "test_field: Invalid kernel size range (-1, 4). "
                    "Values less than 0 are not allowed. Range automatically adjusted to (0, 4)."
                ),
            ],
        ),
        # Adjust non-odd values
        (
            (3, 4),
            3,
            (3, 5),
            ["test_field: Non-zero kernel sizes must be odd. Range (3, 4) automatically adjusted to (3, 5)."],
        ),
        (
            (4, 8),
            0,
            (5, 9),
            ["test_field: Non-zero kernel sizes must be odd. Range (4, 8) automatically adjusted to (5, 9)."],
        ),
        # Special case: keep zero values
        (
            (0, 4),
            0,
            (0, 5),
            ["test_field: Non-zero kernel sizes must be odd. Range (0, 4) automatically adjusted to (0, 5)."],
        ),
        # Fix min > max
        (
            (7, 5),
            3,
            (5, 5),
            ["test_field: Invalid range (7, 5) (min > max). Range automatically adjusted to (5, 5)."],
        ),
        # Multiple adjustments
        (
            (2, 4),
            3,
            (3, 5),
            [
                (
                    "test_field: Invalid kernel size range (2, 4). "
                    "Values less than 3 are not allowed. Range automatically adjusted to (3, 4)."
                ),
                "test_field: Non-zero kernel sizes must be odd. Range (3, 4) automatically adjusted to (3, 5).",
            ],
        ),
    ],
)
def test_process_blur_range(
    value: Any,
    min_value: int,
    expected: tuple[int, int],
    warning_messages: list[str],
) -> None:
    info = MockValidationInfo("test_field")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = fblur.process_blur_range(value, info, min_value)

        assert result == expected
        assert len(w) == len(warning_messages)


@pytest.mark.parametrize("scalar", [5, 5.0, 0])
def test_process_blur_range_rejects_scalar(scalar: Any) -> None:
    """Scalar inputs must be rejected; sampling ranges are tuple-only."""
    info = MockValidationInfo("test_field")
    with pytest.raises(ValueError, match="must be a tuple"):
        fblur.process_blur_range(scalar, info, min_value=0)


def apply_pillow_gaussian_blur(image: np.ndarray, radius: float) -> np.ndarray:
    """Apply Pillow's GaussianBlur to every supported channel layout."""
    if image.shape[-1] == 1:
        result = np.array(Image.fromarray(image[..., 0]).filter(ImageFilter.GaussianBlur(radius=radius)))
        return result[..., None]
    if image.shape[-1] in {3, 4}:
        return np.array(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=radius)))

    return np.stack(
        [
            np.array(Image.fromarray(image[..., channel]).filter(ImageFilter.GaussianBlur(radius=radius)))
            for channel in range(image.shape[-1])
        ],
        axis=-1,
    )


@pytest.mark.parametrize("radius", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("num_channels", [1, 3, 5])
@pytest.mark.parametrize("image_shape", [(2, 3), (9, 11)])
def test_gaussian_blur_auto_kernel_matches_pillow(
    radius: float,
    num_channels: int,
    image_shape: tuple[int, int],
) -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (*image_shape, num_channels), dtype=np.uint8)
    image[0, 0] = 255
    image[-1, -1] = 0

    expected = apply_pillow_gaussian_blur(image, radius)
    transform = A.GaussianBlur(blur_range=(0, 0), sigma_range=(radius, radius), p=1.0)
    result = transform(image=image)["image"]

    np.testing.assert_array_equal(result, expected)


def test_gaussian_blur_auto_kernel_preserves_float32_contract() -> None:
    rng = np.random.default_rng(137)
    image = rng.random((17, 13, 5), dtype=np.float32)
    transform = A.GaussianBlur(blur_range=(0, 0), sigma_range=(0.75, 0.75), p=1.0)

    result = transform(image=image)["image"]

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert result.min() >= 0
    assert result.max() <= 1


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_pillow_gaussian_blur_compose_preserves_singleton_channel(dtype: np.dtype) -> None:
    rng = np.random.default_rng(137)
    if dtype is np.uint8:
        image = rng.integers(0, 256, (17, 13, 1), dtype=np.uint8)
    else:
        image = rng.random((17, 13, 1), dtype=np.float32).astype(dtype)
    original = image.copy()
    sigma = 1.0
    kernel = fblur.create_pillow_gaussian_kernel(sigma)
    expected = fblur.pillow_gaussian_blur(image, kernel)
    transform = A.Compose(
        [A.GaussianBlur(blur_range=(0, 0), sigma_range=(sigma, sigma), p=1.0)],
        seed=137,
    )

    result = transform(image=image)["image"]

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)


def test_gaussian_blur_explicit_kernel_uses_discrete_gaussian() -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (17, 13, 3), dtype=np.uint8)
    sigma = 1.25
    kernel_size = 5
    expected = fpixel.separable_convolve(image, fblur.create_gaussian_kernel_1d(sigma, kernel_size))
    transform = A.GaussianBlur(
        blur_range=(kernel_size, kernel_size),
        sigma_range=(sigma, sigma),
        p=1.0,
    )

    result = transform(image=image)["image"]

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(np.uint8, 137), (np.float16, 0.375), (np.float32, 0.375)],
)
def test_gaussian_blur_compose_preserves_singleton_channel(dtype: np.dtype, value: float) -> None:
    image = np.full((17, 13, 1), value, dtype=dtype)
    original = image.copy()
    transform = A.Compose(
        [A.GaussianBlur(blur_range=(3, 3), sigma_range=(1.0, 1.0), p=1.0)],
        seed=137,
    )

    result = transform(image=image)["image"]

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, image)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("num_channels", [1, 3, 5])
def test_gaussian_blur_true_3d_matches_albucore(dtype: np.dtype, num_channels: int) -> None:
    rng = np.random.default_rng(137)
    shape = (4, 7, 11, num_channels)
    if dtype == np.uint8:
        volume = rng.integers(0, 256, shape, dtype=np.uint8)
    else:
        volume = rng.random(shape, dtype=np.float32)

    transform = A.Compose(
        [
            A.GaussianBlur(
                blur_range=(5, 5),
                sigma_range=(1.25, 1.25),
                volume_mode="3d",
                sigma_z_range=(0.5, 0.5),
                blur_z_range=(3, 3),
                p=1.0,
            ),
        ],
    )

    result = transform(volume=volume)["volume"]
    expected = gaussian_blur3d(volume, sigma=(0.5, 1.25, 1.25), kernel_size=(3, 5, 5))

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("num_channels", [1, 3, 5])
def test_gaussian_blur_true_3d_defaults_to_isotropic_kernel(dtype: np.dtype, num_channels: int) -> None:
    rng = np.random.default_rng(137)
    shape = (4, 7, 11, num_channels)
    if dtype == np.uint8:
        volume = rng.integers(0, 256, shape, dtype=np.uint8)
    else:
        volume = rng.random(shape, dtype=np.float32)
    transform = A.Compose(
        [
            A.GaussianBlur(
                blur_range=(5, 5),
                sigma_range=(1.25, 1.25),
                volume_mode="3d",
                p=1.0,
            ),
        ],
    )

    result = transform(volume=volume)["volume"]
    expected = gaussian_blur3d(volume, sigma=(1.25, 1.25, 1.25), kernel_size=(5, 5, 5))

    np.testing.assert_array_equal(result, expected)


def test_gaussian_blur_true_3d_preserves_unit_spatial_kernel() -> None:
    rng = np.random.default_rng(137)
    volume = rng.integers(0, 256, (4, 7, 11, 3), dtype=np.uint8)
    transform = A.Compose(
        [
            A.GaussianBlur(
                blur_range=(1, 1),
                sigma_range=(1.25, 1.25),
                volume_mode="3d",
                sigma_z_range=(0.75, 0.75),
                blur_z_range=(3, 3),
                p=1.0,
            ),
        ],
    )

    result = transform(volume=volume)["volume"]
    expected = gaussian_blur3d(volume, sigma=(0.75, 1.25, 1.25), kernel_size=(3, 1, 1))

    np.testing.assert_array_equal(result, expected)


def test_gaussian_blur_volume_defaults_to_slice_wise_behavior() -> None:
    rng = np.random.default_rng(137)
    volume = rng.integers(0, 256, (4, 9, 13, 3), dtype=np.uint8)
    transform = A.Compose([A.GaussianBlur(blur_range=(5, 5), sigma_range=(1.25, 1.25), p=1.0)])

    result = transform(volume=volume)["volume"]
    expected = np.stack(
        [A.GaussianBlur(blur_range=(5, 5), sigma_range=(1.25, 1.25), p=1.0)(image=image)["image"] for image in volume],
    )

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_gaussian_blur_true_3d_supports_single_slice_and_zero_sigma_axes(dtype: np.dtype) -> None:
    rng = np.random.default_rng(137)
    shape = (1, 7, 11, 3)
    if dtype == np.uint8:
        volume = rng.integers(0, 256, shape, dtype=np.uint8)
    else:
        volume = rng.random(shape, dtype=np.float32)

    transform = A.Compose(
        [
            A.GaussianBlur(
                blur_range=(0, 0),
                sigma_range=(0.0, 0.0),
                volume_mode="3d",
                sigma_z_range=(0.75, 0.75),
                blur_z_range=(3, 3),
                p=1.0,
            ),
        ],
    )

    result = transform(volume=volume)["volume"]

    assert result.shape == volume.shape
    assert result.dtype == volume.dtype
    if dtype == np.uint8:
        np.testing.assert_array_equal(result, volume)
    else:
        np.testing.assert_allclose(result, volume, rtol=1e-6, atol=1e-6)


def test_gaussian_blur_true_3d_applied_config_replays_after_json_transport() -> None:
    rng = np.random.default_rng(137)
    volume = rng.random((4, 7, 11, 3), dtype=np.float32)
    original = A.Compose(
        [
            A.GaussianBlur(
                blur_range=(3, 7),
                sigma_range=(0.5, 1.5),
                volume_mode="3d",
                sigma_z_range=(0.2, 0.8),
                blur_z_range=(3, 5),
                p=1.0,
            ),
        ],
        save_applied_params=True,
        seed=137,
    )

    original_result = original(volume=volume)
    record = json.loads(json.dumps(original_result["applied_transforms"], allow_nan=False))
    replay = A.Compose.from_applied_transforms(record, seed=137)
    replay_result = replay(volume=volume)

    np.testing.assert_array_equal(replay_result["volume"], original_result["volume"])


@pytest.mark.parametrize("dtype", [np.dtype(np.float16), np.dtype(np.float32)], ids=["float16", "float32"])
@pytest.mark.parametrize(
    "target_name,shape,volume_mode,blur_range",
    [
        ("image", (17, 23, 3), "slice", (0, 0)),
        ("images", (2, 17, 23, 3), "slice", (3, 3)),
        ("volume", (4, 17, 23, 3), "slice", (0, 0)),
        ("volume", (4, 17, 23, 3), "3d", (3, 3)),
        ("volumes", (2, 4, 17, 23, 3), "3d", (3, 3)),
    ],
)
def test_gaussian_blur_accepts_foreign_byte_order_and_float16(target_name, shape, volume_mode, blur_range, dtype):
    native = np.random.default_rng(137).random(shape, dtype=np.float32).astype(dtype)
    foreign = native.astype(dtype.newbyteorder("S"))
    foreign.setflags(write=False)
    original = foreign.copy()
    kwargs = {"sigma_range": (1.0, 1.0), "blur_range": blur_range, "volume_mode": volume_mode, "p": 1.0}
    if volume_mode == "3d":
        kwargs.update(sigma_z_range=(1.0, 1.0), blur_z_range=(3, 3))
    pipeline = A.Compose([A.GaussianBlur(**kwargs)], strict=True, telemetry=False, seed=137)
    reference_input = native.astype(np.float32) if dtype == np.dtype(np.float16) else native

    expected = pipeline(**{target_name: reference_input})[target_name]
    actual = pipeline(**{target_name: foreign})[target_name]

    assert actual.dtype == foreign.dtype
    assert actual.flags.writeable
    assert not np.shares_memory(actual, foreign)
    if dtype == np.dtype(np.float16):
        np.testing.assert_array_max_ulp(actual.astype(np.float16), expected.astype(np.float16), maxulp=1)
    else:
        np.testing.assert_array_equal(actual.astype(np.float32), expected)
    np.testing.assert_array_equal(foreign, original)
