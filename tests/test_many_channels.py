"""Images with more channels than OpenCV accepts (#800), and `(H, W)` images that are wider than that."""

from typing import Any

import numpy as np
import pytest
from albucore import get_opencv_max_channels

import albumentations as A

OPENCV_MAX_CHANNELS = get_opencv_max_channels()
# A two-channel and a one-channel tail take different chunking branches.
WIDE_CHANNELS = (OPENCV_MAX_CHANNELS + 1, OPENCV_MAX_CHANNELS + 2)

PER_CHANNEL_CASES: list[tuple[type[A.ImageOnlyTransform], dict[str, Any]]] = [
    (A.GaussianBlur, {}),
    (A.GaussianBlur, {"blur_range": (3, 3)}),
    (A.GlassBlur, {"mode": "fast"}),
    (A.GlassBlur, {"mode": "exact"}),
    (A.Blur, {}),
    (A.MedianBlur, {}),
    (A.MotionBlur, {}),
    (A.AdvancedBlur, {}),
    (A.Defocus, {}),
    (A.ZoomBlur, {}),
    (A.Sharpen, {"method": "kernel"}),
    (A.Sharpen, {"method": "gaussian"}),
    (A.Emboss, {}),
    (A.UnsharpMask, {}),
    (A.AutoContrast, {}),
    (A.AutoContrast, {"method": "pil", "ignore": 0}),
    (A.Illumination, {"mode": "linear"}),
    (A.Illumination, {"mode": "corner"}),
    (A.Illumination, {"mode": "gaussian"}),
]


def _image(channels: int, dtype: type) -> np.ndarray:
    image = np.random.default_rng(137).integers(0, 256, (20, 24, channels), np.uint8)
    return image if dtype is np.uint8 else (image / 255).astype(dtype)


def _apply(transform: A.BasicTransform, image: np.ndarray) -> np.ndarray:
    return A.Compose([transform], seed=137)(image=image)["image"]


@pytest.mark.parametrize("channels", WIDE_CHANNELS)
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize(("transform_cls", "params"), PER_CHANNEL_CASES)
def test_many_channels_match_separately_processed_parts(
    transform_cls: type[A.ImageOnlyTransform],
    params: dict[str, Any],
    dtype: type,
    channels: int,
) -> None:
    image = _image(channels, dtype)
    original = image.copy()
    transform = transform_cls(p=1, **params)

    result = _apply(transform, image)

    parts = [_apply(transform, part.copy()) for part in np.split(image, [OPENCV_MAX_CHANNELS], axis=-1)]
    assert result.dtype == dtype
    # Float SIMD paths differ in the last bit between channel counts. ZoomBlur averages in float32 also for uint8,
    # where that bit can move a rounded value by one level.
    uint8_tolerance = 1 if transform_cls is A.ZoomBlur else 0
    atol = uint8_tolerance if dtype is np.uint8 else 1e-6
    np.testing.assert_allclose(result, np.concatenate(parts, axis=-1), rtol=0, atol=atol)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_many_channels_channel_shuffle_permutes_every_channel(dtype: type) -> None:
    # Every pixel of a channel holds the channel index, so the output names its source channels.
    image = np.tile(np.arange(WIDE_CHANNELS[1], dtype=dtype), (20, 24, 1))

    result = _apply(A.ChannelShuffle(p=1), image)

    order = result[0, 0]
    np.testing.assert_array_equal(np.sort(order), image[0, 0])
    assert not np.array_equal(order, image[0, 0])
    np.testing.assert_array_equal(result, np.tile(order, (20, 24, 1)))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_many_channels_to_gray_desaturation(dtype: type) -> None:
    image = _image(WIDE_CHANNELS[1], dtype)

    result = _apply(A.ToGray(method="desaturation", num_output_channels=1, p=1), image)

    lowest, highest = image.min(axis=-1, keepdims=True), image.max(axis=-1, keepdims=True)
    if dtype is np.uint8:
        expected = ((lowest.astype(np.uint16) + highest) // 2).astype(np.uint8)
    else:
        expected = (lowest + highest) * 0.5
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_many_channels_shot_noise(dtype: type) -> None:
    image = _image(WIDE_CHANNELS[1], dtype)

    result = _apply(A.ShotNoise(p=1), image)

    assert result.shape == image.shape
    assert result.dtype == dtype


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_many_selected_channels(dtype: type) -> None:
    image = _image(WIDE_CHANNELS[1] + 3, dtype)
    selected = list(range(WIDE_CHANNELS[1]))
    transform = A.SelectiveChannelTransform([A.InvertImg(p=1)], channels=selected, p=1)

    result = _apply(transform, image)

    np.testing.assert_array_equal(result[..., selected], _apply(A.InvertImg(p=1), image[..., selected].copy()))
    np.testing.assert_array_equal(result[..., len(selected) :], image[..., len(selected) :])


@pytest.mark.parametrize("channels", [1, 2, 3, 5, WIDE_CHANNELS[1]])
@pytest.mark.parametrize(
    "transform",
    [
        A.Affine(scale=(2, 2), interpolation=0, p=1),
        A.Affine(rotate=(90, 90), scale=(0.5, 0.5), interpolation=0, p=1),
        A.Perspective(scale=(0.1, 0.1), interpolation=0, p=1),
    ],
)
def test_nearest_warp_picks_the_same_pixels_for_every_channel_count(transform: A.BasicTransform, channels: int) -> None:
    mask = np.random.default_rng(137).integers(0, 256, (100, 200), np.uint8)
    compose = A.Compose([transform], seed=137)
    expected = compose(image=np.repeat(mask[..., None], 3, axis=-1), mask=mask)["mask"]
    compose.set_random_seed(137)

    result = compose(image=np.repeat(mask[..., None], channels, axis=-1), mask=mask)

    np.testing.assert_array_equal(result["mask"], expected)
    np.testing.assert_array_equal(result["image"], np.repeat(expected[..., None], channels, axis=-1))


@pytest.mark.parametrize("channels", [4, WIDE_CHANNELS[1]])
@pytest.mark.parametrize("target", ["image", "images", "volume"])
def test_hsv_returns_unsupported_channel_counts_unchanged_on_every_route(target: str, channels: int) -> None:
    image = np.full((20, 24, channels), 137, np.uint8)
    data = image if target == "image" else np.stack([image] * 2)

    with pytest.warns(UserWarning, match="HueSaturationValue"):
        result = A.Compose([A.HueSaturationValue(p=1)])(**{target: data})[target]

    np.testing.assert_array_equal(result, data, strict=True)


@pytest.mark.parametrize("channels", [4, 6, WIDE_CHANNELS[1]])
@pytest.mark.parametrize("method", ["vahadane", "macenko"])
def test_he_stain_fit_returns_non_rgb_images_unchanged(method: str, channels: int) -> None:
    transform = A.Compose([A.HEStain(method=method, p=1)])
    image = _image(channels, np.uint8)

    with pytest.warns(UserWarning, match="HEStain"):
        result = transform(image=image)["image"]

    np.testing.assert_array_equal(result, image, strict=True)


@pytest.mark.parametrize("transform_cls", [A.PlasmaBrightnessContrast, A.PlasmaShadow])
def test_plasma_is_resized_to_images_wider_than_the_channel_limit(
    transform_cls: type[A.ImageOnlyTransform],
) -> None:
    transform = transform_cls(plasma_size=OPENCV_MAX_CHANNELS + 1, p=1)
    image = np.full((150, 160, 3), 100, np.uint8)

    assert _apply(transform, image).shape == image.shape


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize(
    "transform",
    [
        A.Blur(p=1),
        A.MedianBlur(p=1),
        A.GaussianBlur(p=1),
        A.GlassBlur(p=1),
        A.Morphological(p=1),
        A.UnsharpMask(p=1),
        A.Emboss(p=1),
        A.PadIfNeeded(min_height=32, min_width=160, p=1),
    ],
    ids=lambda transform: type(transform).__name__,
)
def test_direct_call_keeps_a_wide_grayscale_image_two_dimensional(transform: A.BasicTransform, dtype: type) -> None:
    image = _image(1, dtype)[..., 0].repeat(6, axis=1)
    transform.set_random_seed(137)
    expected = transform(image=image[..., None])["image"]
    transform.set_random_seed(137)

    result = transform(image=image)["image"]

    assert result.ndim == 2
    np.testing.assert_array_equal(result, expected.reshape(result.shape))


@pytest.mark.parametrize("channels", [2, 3, 4, 7, 130])
def test_to_gray_desaturation_uint8_equals_widened_midpoint_for_every_value_pair(channels: int) -> None:
    from albumentations.augmentations.pixel import functional as fpixel

    first, second = np.meshgrid(np.arange(256), np.arange(256))
    planes = [first, second] + [(first + second * k) % 256 for k in range(1, channels - 1)]
    image = np.stack(planes, axis=-1).astype(np.uint8)
    original = image.copy()

    result = fpixel.to_gray_desaturation(image)

    widened_sum = image.max(axis=-1, keepdims=True).astype(np.uint16) + image.min(axis=-1, keepdims=True)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, widened_sum >> 1)
    np.testing.assert_array_equal(image, original)
