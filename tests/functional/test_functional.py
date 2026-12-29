import hashlib
from copy import deepcopy
from math import isqrt

import cv2
import numpy as np
import pytest
from albucore import MAX_VALUES_BY_DTYPE, clip, convert_dtype, get_opencv_max_channels
from sklearn.decomposition import NMF

import albumentations as A
import albumentations.augmentations.blur.functional as fblur
import albumentations.augmentations.geometric.functional as fgeometric
import albumentations.augmentations.pixel._functional_color as fcolor
import albumentations.augmentations.pixel._functional_illumination as fillumination
import albumentations.augmentations.pixel._functional_sharpness as fsharpness
import albumentations.augmentations.pixel._functional_torchvision as ftorchvision
import albumentations.augmentations.pixel._functional_weather as fweather
import albumentations.augmentations.pixel.functional as fpixel
from albumentations.augmentations.medical import functional as fmedical
from albumentations.augmentations.pixel._functional_shared import apply_cv2_filter
from albumentations.augmentations.pixel.color_basic import _volume_collection_exposure_gains
from albumentations.core.type_definitions import d4_group_elements
from tests.conftest import (
    IMAGES,
    RECTANGULAR_IMAGES,
    SQUARE_UINT8_IMAGE,
    UINT8_IMAGES,
    VOLUME,
)
from tests.utils import convert_2d_to_target_format


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("shape", [(3, 5), (3, 5, 1)])
@pytest.mark.parametrize(("flip", "axis"), [(fgeometric.hflip, 1), (fgeometric.vflip, 0)])
def test_flip_preserves_grayscale_axes_and_storage(dtype, shape, flip, axis):
    image = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    original = image.copy()
    image.setflags(write=False)

    result = flip(image)

    assert result.dtype == image.dtype
    assert result.shape == shape
    assert np.shares_memory(result, image)
    np.testing.assert_array_equal(result, np.flip(original, axis=axis))
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    ["input_shape", "expected_shape"],
    [[(128, 64), (64, 128)], [(128, 64, 3), (64, 128, 3)]],
)
def test_transpose(input_shape, expected_shape):
    img = np.random.randint(low=0, high=256, size=input_shape, dtype=np.uint8)
    transposed = fgeometric.transpose(img)
    assert transposed.shape == expected_shape


@pytest.mark.parametrize(
    ["input_shape", "expected_shape"],
    [[(128, 64), (64, 128)], [(128, 64, 3), (64, 128, 3)]],
)
def test_transpose_float(input_shape, expected_shape):
    img = np.random.uniform(low=0.0, high=1.0, size=input_shape).astype("float32")
    transposed = fgeometric.transpose(img)
    assert transposed.shape == expected_shape


def test_transpose_volume_matches_numpy():
    volume = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)

    result = fgeometric.transpose(volume)

    np.testing.assert_array_equal(result, volume.transpose(1, 0, 2, 3))


@pytest.mark.parametrize("target", ["image", "mask"])
def test_rot90(target):
    img = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.uint8)
    expected = np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0]], dtype=np.uint8)
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    rotated = fgeometric.rot90(img, "r90")
    np.testing.assert_array_equal(rotated, expected)


@pytest.mark.parametrize("target", ["image", "image_4_channels"])
def test_rot90_float(target):
    img = np.array(
        [[0.0, 0.0, 0.4], [0.0, 0.0, 0.4], [0.0, 0.0, 0.4]],
        dtype=np.float32,
    )
    expected = np.array(
        [[0.4, 0.4, 0.4], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    rotated = fgeometric.rot90(img, "r90")
    np.testing.assert_array_almost_equal_nulp(rotated, expected)


def test_rot90_volume_matches_numpy():
    volume = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)

    result = fgeometric.rot90(volume, "r90")

    np.testing.assert_array_equal(result, np.rot90(volume, 1))


@pytest.mark.parametrize("target", ["image", "mask"])
def test_pad(target):
    img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    expected = np.array(
        [[4, 3, 4, 3], [2, 1, 2, 1], [4, 3, 4, 3], [2, 1, 2, 1]],
        dtype=np.uint8,
    )
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    padded = fgeometric.pad(
        img,
        min_height=4,
        min_width=4,
        border_mode=cv2.BORDER_REFLECT_101,
        value=None,
    )
    np.testing.assert_array_equal(padded, expected)


@pytest.mark.parametrize("target", ["image", "image_4_channels"])
def test_pad_float(target):
    img = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    expected = np.array(
        [
            [0.4, 0.3, 0.4, 0.3],
            [0.2, 0.1, 0.2, 0.1],
            [0.4, 0.3, 0.4, 0.3],
            [0.2, 0.1, 0.2, 0.1],
        ],
        dtype=np.float32,
    )
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    padded_img = fgeometric.pad(
        img,
        min_height=4,
        min_width=4,
        value=None,
        border_mode=cv2.BORDER_REFLECT_101,
    )
    np.testing.assert_array_almost_equal_nulp(padded_img, expected)


@pytest.mark.parametrize(["gamma", "expected"], [(1, 1), (0.8, 3)])
def test_gamma_transform(gamma, expected):
    img = np.ones((100, 100, 3), dtype=np.uint8)
    img = fpixel.gamma_transform(img, gamma=gamma)
    assert img.dtype == np.dtype("uint8")
    np.testing.assert_array_equal(img, expected)


@pytest.mark.parametrize(
    ("gamma", "expected"),
    [
        (0.5, [isqrt(255 * value) for value in range(256)]),
        (2, [value * value // 255 for value in range(256)]),
    ],
)
def test_gamma_transform_uint8_exact_powers(gamma: float, expected: list[int]) -> None:
    image = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)

    result = fpixel.gamma_transform(image, gamma)

    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result.ravel(), expected)


@pytest.mark.parametrize(["gamma", "expected"], [(1, 0.4), (10, 0.00010486)])
def test_gamma_transform_float(gamma, expected):
    img = np.ones((100, 100, 3), dtype=np.float32) * 0.4
    expected = np.ones((100, 100, 3), dtype=np.float32) * expected
    img = fpixel.gamma_transform(img, gamma=gamma)
    assert img.dtype == np.dtype("float32")
    np.testing.assert_allclose(img, expected, atol=1e-6)


def test_gamma_float_equal_uint8():
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    img_f = img.astype(np.float32) / 255.0
    gamma = 0.5

    img = fpixel.gamma_transform(img, gamma)
    img_f = fpixel.gamma_transform(img_f, gamma)

    img = img.astype(np.float32)
    img_f *= 255.0

    np.testing.assert_allclose(img, img_f, atol=1)


@pytest.mark.parametrize("target", ["image", "mask"])
def test_scale(target):
    img = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.uint8)

    # This is upscaling (scale=2), so we expect expansion
    # Using INTER_LINEAR for predictable results
    img = convert_2d_to_target_format([img], target=target)
    scaled = fgeometric.scale(img, scale=2, interpolation=cv2.INTER_LINEAR)

    # Verify upscaling happened correctly
    assert scaled.shape[0] == img.shape[0] * 2
    assert scaled.shape[1] == img.shape[1] * 2

    # Verify interpolation quality: check that corner values are preserved
    if target == "image":
        assert scaled[0, 0, 0] == 1  # Top-left corner
        assert scaled[-1, -1, 0] == 12  # Bottom-right corner
    else:
        assert scaled[0, 0] == 1
        assert scaled[-1, -1] == 12


@pytest.mark.parametrize("target", ["image", "mask"])
def test_scale_downscale(target):
    """Test downscaling with INTER_AREA (best for downscaling)."""
    img = np.arange(100, dtype=np.uint8).reshape(10, 10)

    img = convert_2d_to_target_format([img], target=target)

    # Downscale by 0.5 using INTER_AREA (best for downscaling)
    scaled = fgeometric.scale(img, scale=0.5, interpolation=cv2.INTER_AREA)

    # Verify downscaling happened correctly
    assert scaled.shape[0] == 5
    assert scaled.shape[1] == 5

    assert scaled.dtype == np.uint8


@pytest.mark.parametrize("target", ["image", "mask"])
def test_resize_linear_interpolation(target):
    img = np.array(
        [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]],
        dtype=np.uint8,
    )
    expected = np.array([[2, 2], [4, 4]], dtype=np.uint8)
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    resized_img = fgeometric.resize(img, (2, 2), interpolation=cv2.INTER_LINEAR)
    height, width = resized_img.shape[:2]
    assert height == 2
    assert width == 2
    np.testing.assert_array_equal(resized_img, expected)


@pytest.mark.parametrize("target", ["image", "mask"])
def test_resize_nearest_interpolation(target):
    img = np.array(
        [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]],
        dtype=np.uint8,
    )
    expected = np.array([[1, 1], [3, 3]], dtype=np.uint8)
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    resized_img = fgeometric.resize(img, (2, 2), interpolation=cv2.INTER_NEAREST)
    height, width = resized_img.shape[:2]
    assert height == 2
    assert width == 2
    np.testing.assert_array_equal(resized_img, expected)


@pytest.mark.parametrize("shape", [(100, 100, 3), (100, 100, 1)])
def test_resize_different_height_and_width(shape):
    img = np.ones(shape, dtype=np.uint8)
    resized_img = fgeometric.resize(img, (20, 30), interpolation=cv2.INTER_LINEAR)
    assert resized_img.shape == (20, 30, shape[2])


@pytest.mark.parametrize("target", ["image", "mask"])
def test_resize_default_interpolation_float(target):
    img = np.array(
        [
            [0.1, 0.1, 0.1, 0.1],
            [0.2, 0.2, 0.2, 0.2],
            [0.3, 0.3, 0.3, 0.3],
            [0.4, 0.4, 0.4, 0.4],
        ],
        dtype=np.float32,
    )
    expected = np.array([[0.15, 0.15], [0.35, 0.35]], dtype=np.float32)
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    resized_img = fgeometric.resize(img, (2, 2), interpolation=cv2.INTER_LINEAR)
    height, width = resized_img.shape[:2]
    assert height == 2
    assert width == 2
    np.testing.assert_array_almost_equal_nulp(resized_img, expected)


@pytest.mark.parametrize("target", ["image", "mask"])
def test_resize_nearest_interpolation_float(target):
    img = np.array(
        [
            [0.1, 0.1, 0.1, 0.1],
            [0.2, 0.2, 0.2, 0.2],
            [0.3, 0.3, 0.3, 0.3],
            [0.4, 0.4, 0.4, 0.4],
        ],
        dtype=np.float32,
    )
    expected = np.array([[0.1, 0.1], [0.3, 0.3]], dtype=np.float32)
    img, expected = convert_2d_to_target_format([img, expected], target=target)
    resized_img = fgeometric.resize(img, (2, 2), interpolation=cv2.INTER_NEAREST)
    height, width = resized_img.shape[:2]
    assert height == 2
    assert width == 2
    np.testing.assert_array_equal(resized_img, expected)


@pytest.mark.parametrize(
    "group_element, expected_positions",
    [
        ("r90", (299, 150)),  # Rotated 90 degrees CCW
        ("r180", (249, 199)),  # Rotated 180 degrees
        ("r270", (100, 249)),  # Rotated 270 degrees CCW
    ],
)
def test_keypoint_image_rot90_match(group_element, expected_positions):
    image_shape = (300, 400)  # Non-square dimensions
    img = np.zeros(image_shape, dtype=np.uint8)
    # Placing the keypoint away from the center and edge: (150, 100)
    keypoints = np.array([[150, 100, 0, 1]])

    img[keypoints[0][1], keypoints[0][0]] = 1

    # Rotate the image
    rotated_img = fgeometric.rot90(img, group_element)

    # Rotate the keypoint
    rotated_keypoints = fgeometric.keypoints_rot90(keypoints, group_element, img.shape)[0]

    # Assert that the rotated keypoint lands where expected
    assert rotated_img[int(rotated_keypoints[1]), int(rotated_keypoints[0])] == 1, (
        f"Key point after rotation {group_element} is not at the expected position {expected_positions}, "
        f"but at {rotated_keypoints}"
    )


@pytest.mark.parametrize(
    "img, tiles, mapping, expected",
    [
        # Test with empty tiles - image should remain unchanged
        (
            np.array([[1, 1], [2, 2]], dtype=np.uint8),
            np.empty((0, 4), dtype=np.int32),
            [0],
            np.array([[1, 1], [2, 2]], dtype=np.uint8),
        ),
        # Test with empty mapping - image should remain unchanged
        (
            np.array([[1, 1], [2, 2]], dtype=np.uint8),
            np.array([[0, 0, 2, 2]]),
            None,
            np.array([[1, 1], [2, 2]], dtype=np.uint8),
        ),
        # Test with one tile that covers the whole image - should behave as if the image is unchanged
        (
            np.array([[1, 1], [2, 2]], dtype=np.uint8),
            np.array([[0, 0, 2, 2]]),
            [0],
            np.array([[1, 1], [2, 2]], dtype=np.uint8),
        ),
        # Test with splitting tiles horizontally
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            np.array([[0, 0, 2, 1], [0, 1, 2, 2]]),
            [1, 0],
            np.array([[2, 1], [4, 3]], dtype=np.uint8),  # Corrected expectation
        ),
        # Test with splitting tiles vertically
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            np.array([[0, 0, 1, 2], [1, 0, 2, 2]]),
            [1, 0],
            np.array([[3, 4], [1, 2]], dtype=np.uint8),  # Corrected expectation
        ),
    ],
)
def test_swap_tiles_on_image(img, tiles, mapping, expected):
    result_img = fgeometric.swap_tiles_on_image(img, tiles, mapping)
    np.testing.assert_array_equal(result_img, expected)


@pytest.mark.parametrize("image", IMAGES)
@pytest.mark.parametrize("threshold", [0.0, 1 / 3, 2 / 3, 1.0])
def test_solarize(image, threshold):
    max_value = MAX_VALUES_BY_DTYPE[image.dtype]
    check_img = image.copy()

    cond = check_img >= threshold * max_value
    check_img[cond] = max_value - check_img[cond]

    result_img = fpixel.solarize(image, threshold=threshold)

    np.testing.assert_allclose(result_img, check_img, rtol=1e-5, atol=1e-8, equal_nan=False)
    assert np.min(result_img) >= 0
    assert np.max(result_img) <= max_value


def test_solarize_value_range_property():
    """Property test: solarize preserves value ranges for any threshold."""
    import hypothesis.strategies as st
    from hypothesis import given, settings

    @given(
        dtype=st.sampled_from([np.uint8, np.float32]),
        shape=st.tuples(
            st.integers(10, 100),  # height
            st.integers(10, 100),  # width
            st.integers(1, 3),  # channels
        ),
        threshold=st.floats(0.0, 1.0, allow_subnormal=False),
    )
    @settings(max_examples=50, deadline=3000)
    def property_test(dtype, shape, threshold):
        if dtype == np.uint8:
            image = np.random.randint(0, 256, shape, dtype=np.uint8)
        else:
            image = np.random.uniform(0, 1, shape).astype(np.float32)

        max_value = MAX_VALUES_BY_DTYPE[dtype]
        result = fpixel.solarize(image, threshold=threshold)

        # Value range must be preserved
        assert np.min(result) >= 0
        assert np.max(result) <= max_value
        # Shape and dtype must be preserved
        assert result.shape == image.shape
        assert result.dtype == dtype

    property_test()


def test_equalize_grayscale(image_256x256_1ch_uint8):
    img = image_256x256_1ch_uint8
    np.testing.assert_array_equal(cv2.equalizeHist(img), fpixel.equalize(img, mode="cv")[:, :, 0])


def test_equalize_rgb():
    img = SQUARE_UINT8_IMAGE

    # Vectorized: use list comprehension instead of manual loop (cleaner and equally fast)
    _img = img.copy()
    _img = np.stack([cv2.equalizeHist(_img[..., i]) for i in range(3)], axis=-1)
    np.testing.assert_array_equal(_img, fpixel.equalize(img, mode="cv"))

    _img = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    img_cv = _img.copy()
    img_cv[..., 0] = cv2.equalizeHist(_img[..., 0])
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_YCrCb2RGB)
    np.testing.assert_array_equal(img_cv, fpixel.equalize(img, mode="cv", by_channels=False))


@pytest.mark.parametrize("shape", [(64, 64, 5), (1024, 1024, 3)])
def test_equalize_multichannel(shape):
    rng = np.random.default_rng(137)
    img = rng.integers(0, 256, shape, dtype=np.uint8)

    expected = np.stack(
        [cv2.equalizeHist(img[..., channel_idx]) for channel_idx in range(img.shape[2])],
        axis=-1,
    )

    np.testing.assert_array_equal(fpixel.equalize(img, mode="cv"), expected)


def test_equalize_grayscale_mask():
    # Need fresh image for this test - equalize depends on histogram
    rng = np.random.default_rng(137)
    img = rng.integers(0, 256, (256, 256, 1), dtype=np.uint8)

    mask = np.zeros((256, 256, 1), dtype=bool)
    mask[:10, :10] = True

    cv2_result = cv2.equalizeHist(img[:10, :10, 0])  # cv2.equalizeHist expects 2D array
    albumentations_result = fpixel.equalize(img, mask=mask, mode="cv")[:10, :10, 0]

    np.testing.assert_array_equal(cv2_result, albumentations_result)


def test_equalize_rgb_mask():
    # Need fresh image for this test - equalize depends on histogram
    rng = np.random.default_rng(137)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)

    mask = np.zeros((256, 256, 1), dtype=bool)
    mask[:10, :10] = True

    # Vectorized: use list comprehension instead of manual loop
    _img = img.copy()[:10, :10]
    _img = np.stack([cv2.equalizeHist(_img[..., i]) for i in range(3)], axis=-1)
    np.testing.assert_array_equal(_img, fpixel.equalize(img, mask, mode="cv")[:10, :10])

    _img = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    img_cv = _img.copy()[:10, :10]
    img_cv[..., 0] = cv2.equalizeHist(img_cv[..., 0])
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_YCrCb2RGB)
    np.testing.assert_array_equal(
        img_cv,
        fpixel.equalize(img, mask=mask, mode="cv", by_channels=False)[:10, :10],
    )

    mask = np.zeros((256, 256, 3), dtype=bool)
    mask[:10, :10, 0] = True
    mask[10:20, 10:20, 1] = True
    mask[20:30, 20:30, 2] = True
    img_r = img.copy()[:10, :10, 0]
    img_g = img.copy()[10:20, 10:20, 1]
    img_b = img.copy()[20:30, 20:30, 2]

    img_r = cv2.equalizeHist(img_r)
    img_g = cv2.equalizeHist(img_g)
    img_b = cv2.equalizeHist(img_b)

    result_img = fpixel.equalize(img, mask=mask, mode="cv")
    np.testing.assert_array_equal(img_r, result_img[:10, :10, 0])
    np.testing.assert_array_equal(img_g, result_img[10:20, 10:20, 1])
    np.testing.assert_array_equal(img_b, result_img[20:30, 20:30, 2])


def test_equalize_uniform_image():
    """Test that equalize with uniform histogram returns identity (no change).

    When the image has a uniform histogram (all pixels same value),
    equalization should return the image unchanged (identity LUT).
    """
    uniform_img = np.full((100, 100, 1), 128, dtype=np.uint8)

    result = fpixel.equalize(uniform_img, mode="cv")

    # Should be unchanged (identity operation)
    np.testing.assert_array_equal(result, uniform_img)

    # Test with mask as well
    mask = np.ones((100, 100, 1), dtype=bool)
    result_masked = fpixel.equalize(uniform_img, mask=mask, mode="cv")
    np.testing.assert_array_equal(result_masked, uniform_img)


@pytest.mark.parametrize(
    "img",
    [
        np.random.randint(0, 256, (100, 100, 1), dtype=np.uint8),
        np.random.random((100, 100, 1)).astype(np.float32),
    ],
)
def test_shift_hsv_gray(img):
    fpixel.shift_hsv(img, 0.5, 0.5, 0.5)


@pytest.mark.parametrize(
    "tiles, expected",
    [
        # Simple case with two different shapes
        (
            np.array([[0, 0, 2, 2], [0, 2, 2, 4], [2, 0, 4, 2], [2, 2, 4, 4]]),
            {(2, 2): [0, 1, 2, 3]},
        ),
        # Tiles with three different shapes
        (
            np.array([[0, 0, 1, 3], [0, 3, 1, 6], [1, 0, 4, 3], [1, 3, 4, 6]]),
            {(1, 3): [0, 1], (3, 3): [2, 3]},
        ),
        # Single tile
        (np.array([[0, 0, 1, 1]]), {(1, 1): [0]}),
        # No tiles
        (np.array([]).reshape(0, 4), {}),
        # All tiles having the same shape
        (np.array([[0, 0, 2, 2], [2, 2, 4, 4], [4, 4, 6, 6]]), {(2, 2): [0, 1, 2]}),
    ],
)
def test_create_shape_groups(tiles, expected):
    result = fgeometric.create_shape_groups(tiles)
    assert len(result) == len(expected), "Incorrect number of shape groups"
    for shape in expected:
        assert shape in result, f"Shape {shape} is not in the result"
        assert sorted(result[shape]) == sorted(
            expected[shape],
        ), f"Incorrect indices for shape {shape}"


@pytest.mark.parametrize(
    "shape_groups, random_seed, expected_output",
    [
        # Test with a simple case of one group
        ({(2, 2): [0, 1, 2, 3]}, 3, [3, 2, 1, 0]),
        # Test with multiple groups and ensure that random state affects the shuffle consistently
        ({(2, 2): [0, 1, 2, 3], (1, 1): [4]}, 0, [2, 0, 1, 3, 4]),
        # All tiles having the same shape should be shuffled within themselves
        ({(2, 2): [0, 1, 2]}, 3, [2, 1, 0]),
    ],
)
def test_shuffle_tiles_within_shape_groups(shape_groups, random_seed, expected_output):
    generator = np.random.default_rng(random_seed)
    shape_groups_original = deepcopy(shape_groups)
    actual_output = fgeometric.shuffle_tiles_within_shape_groups(
        shape_groups,
        generator,
    )
    assert shape_groups == shape_groups_original, "Input shape groups should not be modified"
    np.testing.assert_array_equal(actual_output, expected_output)


@pytest.mark.parametrize(
    "group_member,expected",
    [
        ("e", np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])),  # Identity
        (
            "r90",
            np.array([[2, 5, 8], [1, 4, 7], [0, 3, 6]]),
        ),  # Rotate 90 degrees counterclockwise
        ("r180", np.array([[8, 7, 6], [5, 4, 3], [2, 1, 0]])),  # Rotate 180 degrees
        (
            "r270",
            np.array([[6, 3, 0], [7, 4, 1], [8, 5, 2]]),
        ),  # Rotate 270 degrees counterclockwise
        ("v", np.array([[6, 7, 8], [3, 4, 5], [0, 1, 2]])),  # Vertical flip
        (
            "t",
            np.array([[0, 3, 6], [1, 4, 7], [2, 5, 8]]),
        ),  # Transpose (reflect over main diagonal)
        ("h", np.array([[2, 1, 0], [5, 4, 3], [8, 7, 6]])),  # Horizontal flip
        (
            "hvt",
            np.array([[8, 5, 2], [7, 4, 1], [6, 3, 0]]),
        ),  # Transpose (reflect over anti-diagonal)
    ],
)
def test_d4_transformations(group_member, expected):
    img = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.uint8)
    transformed_img = fgeometric.d4(img, group_member)
    np.testing.assert_array_equal(
        transformed_img,
        expected,
        err_msg=f"Failed for transformation {group_member}",
    )


def get_md5_hash(image):
    image_bytes = image.tobytes()
    hash_md5 = hashlib.md5(usedforsecurity=False)
    hash_md5.update(image_bytes)
    return hash_md5.hexdigest()


@pytest.mark.parametrize("image", IMAGES)
def test_d4_unique(image):
    hashes = set()
    for element in d4_group_elements:
        hashes.add(get_md5_hash(fgeometric.d4(image, element)))

    assert len(hashes) == len(
        set(hashes),
    ), "d4 should generate unique images for all group elements"


@pytest.mark.parametrize("image", RECTANGULAR_IMAGES)
@pytest.mark.parametrize("group_member", d4_group_elements)
def test_d4_output_shape_with_group(image, group_member):
    result = fgeometric.d4(image, group_member)
    if group_member in ["r90", "r270", "t", "hvt"]:
        assert result.shape[:2] == image.shape[:2][::-1], "Output shape should be the transpose of input shape"
    else:
        assert result.shape == image.shape, "Output shape should match input shape"


@pytest.mark.parametrize("image", RECTANGULAR_IMAGES)
def test_transpose_output_shape(image):
    result = fgeometric.transpose(image)
    assert result.shape[:2] == image.shape[:2][::-1], "Output shape should be the transpose of input shape"


@pytest.mark.parametrize("image", RECTANGULAR_IMAGES)
@pytest.mark.parametrize("group_element", ["e", "r90", "r180", "r270"])
def test_d4_output_shape_with_group_element(image, group_element):
    result = fgeometric.rot90(image, group_element)
    if group_element in {"r90", "r270"}:
        assert result.shape[:2] == image.shape[:2][::-1], "Output shape should be the transpose of input shape"
    else:
        assert result.shape == image.shape, "Output shape should match input shape"


base_matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
expected_main_diagonal = np.array([[1, 4, 7], [2, 5, 8], [3, 6, 9]])
expected_second_diagonal = np.array([[9, 6, 3], [8, 5, 2], [7, 4, 1]])


def create_test_matrix(matrix, shape):
    if len(shape) == 2:
        return matrix
    if len(shape) == 3:
        return np.stack([matrix] * shape[2], axis=-1)
    return None


@pytest.mark.parametrize("shape", [(3, 3), (3, 3, 1), (3, 3, 3), (3, 3, 7)])
def test_transpose_2(shape):
    img = create_test_matrix(base_matrix, shape)
    expected_main = create_test_matrix(expected_main_diagonal, shape)
    expected_second = create_test_matrix(expected_second_diagonal, shape)

    np.testing.assert_array_equal(fgeometric.transpose(img), expected_main)
    transposed_axis1 = fgeometric.transpose(fgeometric.rot90(img, "r180"))
    np.testing.assert_array_equal(transposed_axis1, expected_second)


def test_planckian_jitter_blackbody():
    img = np.array(
        [
            [
                [0.4963, 0.6977, 0.1759],
                [0.7682, 0.8, 0.2698],
                [0.0885, 0.161, 0.1507],
                [0.132, 0.2823, 0.0317],
            ],
            [
                [0.3074, 0.6816, 0.2081],
                [0.6341, 0.9152, 0.9298],
                [0.4901, 0.3971, 0.7231],
                [0.8964, 0.8742, 0.7423],
            ],
            [
                [0.4556, 0.4194, 0.5263],
                [0.6323, 0.5529, 0.2437],
                [0.3489, 0.9527, 0.5846],
                [0.4017, 0.0362, 0.0332],
            ],
            [
                [0.0223, 0.1852, 0.1387],
                [0.1689, 0.3734, 0.2422],
                [0.2939, 0.3051, 0.8155],
                [0.5185, 0.932, 0.7932],
            ],
        ],
    )

    expected_blackbody_plankian_jitter = np.array(
        [
            [
                [0.735, 0.6977, 0.0691],
                [1.0, 0.8, 0.1059],
                [0.1311, 0.161, 0.0592],
                [0.1955, 0.2823, 0.0124],
            ],
            [
                [0.4553, 0.6816, 0.0817],
                [0.9391, 0.9152, 0.365],
                [0.7258, 0.3971, 0.2839],
                [1.0, 0.8742, 0.2914],
            ],
            [
                [0.6748, 0.4194, 0.2066],
                [0.9364, 0.5529, 0.0957],
                [0.5167, 0.9527, 0.2295],
                [0.5949, 0.0362, 0.013],
            ],
            [
                [0.033, 0.1852, 0.0545],
                [0.2501, 0.3734, 0.0951],
                [0.4353, 0.3051, 0.3202],
                [0.7679, 0.932, 0.3114],
            ],
        ],
    )

    img = img.astype(np.float32)
    blackbody_plankian_jitter = fpixel.planckian_jitter(
        img,
        temperature=3500,
        mode="blackbody",
    )
    np.testing.assert_allclose(
        blackbody_plankian_jitter,
        expected_blackbody_plankian_jitter,
        atol=1e-4,
        rtol=1e-5,
        equal_nan=False,
    )


def test_planckian_jitter_cied():
    img = np.array(
        [
            [
                [0.4963, 0.6977, 0.1759],
                [0.7682, 0.8, 0.2698],
                [0.0885, 0.161, 0.1507],
                [0.132, 0.2823, 0.0317],
            ],
            [
                [0.3074, 0.6816, 0.2081],
                [0.6341, 0.9152, 0.9298],
                [0.4901, 0.3971, 0.7231],
                [0.8964, 0.8742, 0.7423],
            ],
            [
                [0.4556, 0.4194, 0.5263],
                [0.6323, 0.5529, 0.2437],
                [0.3489, 0.9527, 0.5846],
                [0.4017, 0.0362, 0.0332],
            ],
            [
                [0.0223, 0.1852, 0.1387],
                [0.1689, 0.3734, 0.2422],
                [0.2939, 0.3051, 0.8155],
                [0.5185, 0.932, 0.7932],
            ],
        ],
    )

    expected_cied_plankian_jitter = np.array(
        [
            [
                [0.6058, 0.6977, 0.1149],
                [0.9377, 0.8000, 0.1762],
                [0.1080, 0.1610, 0.0984],
                [0.1611, 0.2823, 0.0207],
            ],
            [
                [0.3752, 0.6816, 0.1359],
                [0.7740, 0.9152, 0.6072],
                [0.5982, 0.3971, 0.4722],
                [1.0000, 0.8742, 0.4848],
            ],
            [
                [0.5561, 0.4194, 0.3437],
                [0.7718, 0.5529, 0.1592],
                [0.4259, 0.9527, 0.3818],
                [0.4903, 0.0362, 0.0217],
            ],
            [
                [0.0272, 0.1852, 0.0906],
                [0.2062, 0.3734, 0.1582],
                [0.3587, 0.3051, 0.5326],
                [0.6329, 0.9320, 0.5180],
            ],
        ],
    )
    img = img.astype(np.float32)
    cied_plankian_jitter = fpixel.planckian_jitter(img, temperature=4500, mode="cied")
    np.testing.assert_allclose(
        cied_plankian_jitter,
        expected_cied_plankian_jitter,
        atol=1e-4,
        rtol=1e-5,
        equal_nan=False,
    )


@pytest.mark.parametrize("mode", ["blackbody", "cied"])
def test_planckian_jitter_edge_cases(mode):
    img = np.ones((10, 10, 3), dtype=np.float32)

    # Get min and max temperatures for the mode
    min_temp = min(fpixel.PLANCKIAN_COEFFS[mode].keys())
    max_temp = max(fpixel.PLANCKIAN_COEFFS[mode].keys())

    # Test cases
    test_temperatures = [
        min_temp - 500,  # Below minimum
        min_temp,  # At minimum
        min_temp + 100,  # Just above minimum
        (min_temp + max_temp) // 2,  # Middle of the range
        max_temp - 100,  # Just below maximum
        max_temp,  # At maximum
        max_temp + 500,  # Above maximum
    ]

    for temp in test_temperatures:
        result = fpixel.planckian_jitter(img, temp, mode)

        # Check that the output is a valid image
        assert result.shape == img.shape
        assert result.dtype == img.dtype
        assert np.all(result >= 0) and np.all(result <= 1)

        # Check that the function didn't modify the input image
        assert not np.array_equal(result, img)

        # For temperatures outside the range, check if they're clamped correctly
        if temp < min_temp:
            np.testing.assert_allclose(result, fpixel.planckian_jitter(img, min_temp, mode))
        elif temp > max_temp:
            np.testing.assert_allclose(result, fpixel.planckian_jitter(img, max_temp, mode))


def test_planckian_jitter_interpolation():
    img = np.ones((10, 10, 3), dtype=np.float32)
    mode = "blackbody"

    # Test interpolation between two known temperatures
    temp1, temp2 = 4000, 4500
    result1 = fpixel.planckian_jitter(img, temp1, mode)
    result2 = fpixel.planckian_jitter(img, temp2, mode)
    result_mid = fpixel.planckian_jitter(img, (temp1 + temp2) // 2, mode)

    # The mid-temperature result should be between the two extremes
    assert np.all(
        (result_mid >= np.minimum(result1, result2)) & (result_mid <= np.maximum(result1, result2)),
    )


@pytest.mark.parametrize("mode", ["blackbody", "cied"])
def test_planckian_jitter_consistency(mode):
    img = np.ones((10, 10, 3), dtype=np.float32)

    # Test consistency of results for the same temperature
    temp = 5000
    result1 = fpixel.planckian_jitter(img, temp, mode)
    result2 = fpixel.planckian_jitter(img, temp, mode)
    np.testing.assert_allclose(result1, result2)


def test_planckian_jitter_invalid_mode():
    img = np.ones((10, 10, 3), dtype=np.float32)

    with pytest.raises(KeyError):
        fpixel.planckian_jitter(img, 5000, "invalid_mode")


@pytest.mark.parametrize(
    ("image", "num_channels"),
    [
        (SQUARE_UINT8_IMAGE, 3),
        (VOLUME, 3),
    ],
)
def test_random_tone_curve(image, num_channels):
    low_y = 0.1
    high_y = 0.9

    result_float_value = fpixel.move_tone_curve(image, low_y, high_y, num_channels)
    result_array_value = fpixel.move_tone_curve(
        image,
        np.array([low_y] * num_channels),
        np.array([high_y] * num_channels),
        num_channels,
    )

    np.testing.assert_array_equal(result_float_value, result_array_value)

    assert result_float_value.dtype == image.dtype
    assert result_float_value.shape == image.shape


@pytest.mark.parametrize("image", UINT8_IMAGES)
@pytest.mark.parametrize(
    "color_shift, intensity",
    [
        (0, 0),  # No noise
        (0.5, 0.5),  # Medium noise
        (1, 1),  # Maximum noise
    ],
)
def test_iso_noise(image, color_shift, intensity):
    """Test that iso_noise produces expected noise levels."""
    # Convert image to float and back
    float_image = convert_dtype(image, np.float32)

    # Generate noise using the same random state instance
    rng = np.random.default_rng(42)
    result_uint8 = fpixel.iso_noise(
        image,
        color_shift=color_shift,
        intensity=intensity,
        random_generator=rng,
    )

    rng = np.random.default_rng(42)
    result_float = fpixel.iso_noise(
        float_image,
        color_shift=color_shift,
        intensity=intensity,
        random_generator=rng,
    )

    # Convert float result back to uint8
    result_float = fpixel.convert_dtype(result_float, dtype=np.uint8)

    # Calculate noise
    noise = result_uint8.astype(np.float32) - image.astype(np.float32)
    np.mean(noise)
    np.std(noise)

    if intensity == 0:
        # For zero intensity, expect no noise
        np.testing.assert_array_equal(result_uint8, image)
        np.testing.assert_array_equal(result_float, image)
    else:
        # Check that float and uint8 results are close
        np.testing.assert_allclose(result_uint8, result_float, rtol=1e-5, atol=1)


@pytest.mark.parametrize(
    "input_image, num_output_channels, expected_shape",
    [
        (np.zeros((1, 10, 1), dtype=np.uint8), 3, (1, 10, 3)),
        (np.zeros((10, 1, 1), dtype=np.uint8), 3, (10, 1, 3)),
        (np.zeros((10, 10, 1), dtype=np.float32), 4, (10, 10, 4)),
        (np.zeros((10, 10, 1), dtype=np.float32), 2, (10, 10, 2)),
    ],
)
def test_grayscale_to_multichannel(input_image, num_output_channels, expected_shape):
    result = fpixel.grayscale_to_multichannel(input_image, num_output_channels)
    assert result.shape == expected_shape
    np.testing.assert_array_equal(result[..., 0], result[..., 1])  # All channels should be identical


def test_grayscale_to_multichannel_preserves_values_simple():
    input_image = np.random.randint(0, 256, (10, 10, 1), dtype=np.uint8)
    result = fpixel.grayscale_to_multichannel(input_image, num_output_channels=3)
    np.testing.assert_array_equal(result[..., 0], input_image[..., 0])
    np.testing.assert_array_equal(result[..., 1], input_image[..., 0])
    np.testing.assert_array_equal(result[..., 2], input_image[..., 0])


def test_grayscale_to_multichannel_default_channels():
    input_image = np.zeros((10, 10, 1), dtype=np.uint8)
    result = fpixel.grayscale_to_multichannel(input_image, num_output_channels=3)
    assert result.shape == (10, 10, 3)


def create_test_image(height, width, channels, dtype):
    if dtype == np.uint8:
        return np.random.randint(0, 256, (height, width, channels), dtype=dtype)
    return np.random.rand(height, width, channels).astype(dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_to_gray_weighted_average(dtype):
    img = create_test_image(10, 10, 3, dtype)
    result = fpixel.to_gray_weighted_average(img)
    expected = np.dot(img[..., :3], [0.299, 0.587, 0.114])[..., np.newaxis]
    if dtype == np.uint8:
        expected = expected.astype(np.uint8)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_to_gray_from_lab(dtype):
    img = create_test_image(10, 10, 3, dtype)
    result = fpixel.to_gray_from_lab(img)
    expected = clip(cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., :1], dtype=dtype)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1)


@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        (fpixel.linear_transformation_rgb, {"transformation_matrix": np.eye(3, dtype=np.float32)}),
        (fpixel.to_gray_weighted_average, {}),
        (fpixel.to_gray_from_lab, {}),
    ],
)
def test_channel_color_operations_reject_five_dimensional_inputs(function, kwargs):
    image = np.zeros((2, 3, 5, 7, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        function(image, **kwargs)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [3, 4, 5])
def test_to_gray_desaturation(dtype, channels):
    img = create_test_image(10, 10, channels, dtype)
    result = fpixel.to_gray_desaturation(img)
    expected = (
        np.max(img.astype(np.float32), axis=-1, keepdims=True) + np.min(img.astype(np.float32), axis=-1, keepdims=True)
    ) / 2
    if dtype == np.uint8:
        expected = expected.astype(np.uint8)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [3, 4, 5])
def test_to_gray_average(dtype, channels):
    img = create_test_image(10, 10, channels, dtype)
    result = fpixel.to_gray_average(img)
    expected = np.mean(img, axis=-1, keepdims=True)
    if dtype == np.uint8:
        expected = expected.astype(np.uint8)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [3, 4, 5])
def test_to_gray_max(dtype, channels):
    img = create_test_image(10, 10, channels, dtype)
    result = fpixel.to_gray_max(img)
    expected = np.max(img, axis=-1, keepdims=True)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [3, 4, 5])
def test_to_gray_pca(dtype, channels):
    img = create_test_image(10, 10, channels, dtype)
    result = fpixel.to_gray_pca(img)
    assert result.shape == (10, 10, 1)
    assert result.dtype == dtype
    if dtype == np.uint8:
        assert result.min() >= 0 and result.max() <= 255
    else:
        assert result.min() >= 0 and result.max() <= 1


@pytest.mark.parametrize(
    "func",
    [
        fpixel.to_gray_weighted_average,
        fpixel.to_gray_from_lab,
        fpixel.to_gray_desaturation,
        fpixel.to_gray_average,
        fpixel.to_gray_max,
        fpixel.to_gray_pca,
    ],
)
def test_float32_uint8_consistency(func):
    img_uint8 = create_test_image(10, 10, 3, np.uint8)
    img_float32 = img_uint8.astype(np.float32) / 255.0

    result_uint8 = func(img_uint8)
    result_float32 = func(img_float32)

    np.testing.assert_allclose(
        result_uint8 / 255.0,
        result_float32,
        rtol=1e-5,
        atol=1e-2,
    )


@pytest.mark.parametrize(
    "shape, dtype, clip_limit, tile_grid_size",
    [
        ((100, 100, 1), np.uint8, 2.0, (8, 8)),  # Grayscale uint8
        ((100, 100, 3), np.uint8, 2.0, (8, 8)),  # RGB uint8
        ((50, 50, 1), np.float32, 3.0, (4, 4)),  # Grayscale float32
        ((50, 50, 3), np.float32, 3.0, (4, 4)),  # RGB float32
    ],
)
def test_clahe(shape, dtype, clip_limit, tile_grid_size):
    if dtype == np.uint8:
        img = np.random.randint(0, 256, shape, dtype=dtype)
    else:
        img = np.random.rand(*shape).astype(dtype)

    result = fpixel.clahe(img, clip_limit, tile_grid_size)

    assert result.shape == img.shape
    assert result.dtype == img.dtype
    assert np.any(result != img)  # Ensure the image has changed


@pytest.mark.parametrize("shape", [(224, 224), (65, 97)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_clahe_rgb_matches_strided_lightness_reference(shape: tuple[int, int], dtype: type[np.generic]) -> None:
    height, width = shape
    source = np.random.default_rng(137).integers(0, 256, (height, width + 4, 3), dtype=np.uint8)
    image = (source if dtype == np.uint8 else (source.astype(np.float32) / 255).astype(dtype))[:, 2:-2]
    image.setflags(write=False)
    before = image.copy()
    clip_limit, grid = 2.3, (8, 8)
    lab = cv2.cvtColor(convert_dtype(image, np.uint8), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid).apply(lab[..., 0])
    expected = convert_dtype(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), dtype)

    result = fpixel.clahe(image, clip_limit, grid)

    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(image, before, strict=True)
    assert result.dtype == image.dtype
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_chromatic_aberration_matches_strided_channel_reference(dtype: type[np.generic]) -> None:
    source = np.random.default_rng(137).integers(0, 256, (63, 75, 3), dtype=np.uint8)
    if dtype != np.uint8:
        source = (source.astype(np.float32) / 255).astype(dtype)
    image = source[:, 2:-2]
    image.setflags(write=False)
    before = image.copy()
    working = convert_dtype(image, np.uint8)
    height, width = working.shape[:2]
    camera = np.array([[width, 0, (width - 1) / 2], [0, height, (height - 1) / 2], [0, 0, 1]], dtype=np.float32)
    red_coeffs = np.array([0.1, 0.06, 0, 0], dtype=np.float32)
    blue_coeffs = np.array([-0.1, -0.06, 0, 0], dtype=np.float32)

    def maps_for(coeffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return cv2.initUndistortRectifyMap(
            cameraMatrix=camera,
            distCoeffs=coeffs,
            R=None,
            newCameraMatrix=camera,
            size=(width, height),
            m1type=cv2.CV_32FC1,
        )

    red = fsharpness._distort_channel(working[..., 0], maps_for(red_coeffs), cv2.INTER_LINEAR)
    blue = fsharpness._distort_channel(working[..., 2], maps_for(blue_coeffs), cv2.INTER_LINEAR)
    expected = convert_dtype(np.dstack((red, working[..., 1], blue)), dtype)

    result = fpixel.chromatic_aberration(image, 0.1, 0.06, -0.1, -0.06, cv2.INTER_LINEAR)

    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(image, before, strict=True)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_chromatic_aberration_images_matches_per_image_and_builds_maps_once(dtype, layout, monkeypatch) -> None:
    base = np.random.default_rng(137).integers(0, 256, (5, 40, 60, 3), dtype=np.uint8)
    if dtype != np.uint8:
        base = (base.astype(np.float32) / 255).astype(dtype)
    images = base[:, :, 4:-4] if layout == "strided" else base.copy()
    before = images.copy()
    expected = np.stack(
        [fpixel.chromatic_aberration(image, 0.1, 0.06, -0.1, -0.06, cv2.INTER_LINEAR) for image in images]
    )

    builds = 0
    original = cv2.initUndistortRectifyMap

    def counting(*args, **kwargs):
        nonlocal builds
        builds += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cv2, "initUndistortRectifyMap", counting)
    result = fpixel.chromatic_aberration_images(images, 0.1, 0.06, -0.1, -0.06, cv2.INTER_LINEAR)

    assert builds == 2
    assert result.dtype == images.dtype
    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(images, before, strict=True)
    assert not np.shares_memory(result, images)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_apply_atmospheric_fog_images_matches_per_image_and_computes_exp_once(
    dtype, channels, layout, monkeypatch
) -> None:
    rng = np.random.default_rng(137)
    base = rng.integers(0, 256, (5, 30, 50, channels), dtype=np.uint8)
    if dtype != np.uint8:
        base = (base.astype(np.float32) / 255 * (255 if dtype == np.float16 else 1)).astype(dtype)
    images = base[:, :, 5:-5] if layout == "strided" else base[:, :, :40].copy()
    before = images.copy()
    depth_map = rng.random((30, 40)).astype(np.float32)
    fog_color = (200.0, 190.0, 180.0)
    expected = np.stack([fpixel.apply_atmospheric_fog(image, 1.7, fog_color, depth_map) for image in images])

    exp_calls = 0
    original = fweather.albucore_exp

    def counting(*args, **kwargs):
        nonlocal exp_calls
        exp_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fweather, "albucore_exp", counting)
    result = fpixel.apply_atmospheric_fog_images(images, 1.7, fog_color, depth_map)

    assert exp_calls == 1
    assert result.dtype == images.dtype
    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(images, before, strict=True)
    assert not np.shares_memory(result, images)


def test_atmospheric_fog_batch_returns_unsupported_dtype_unchanged() -> None:
    images = np.random.default_rng(0).integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)

    result = A.AtmosphericFog().apply_to_images(
        images, density=1.0, depth_map=np.zeros((16, 16), dtype=np.float32), fog_color_scaled=None
    )

    assert result is images


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
@pytest.mark.parametrize("center", [(30, 20), (59, 39)])
def test_lens_flare_batch_matches_per_image_and_renders_the_layer_once(dtype, layout, center, monkeypatch) -> None:
    base = np.random.default_rng(137).integers(0, 256, (5, 40, 70, 3), dtype=np.uint8)
    if dtype != np.uint8:
        base = (base.astype(np.float32) / 255).astype(dtype)
    images = base[:, :, 4:-6] if layout == "strided" else base[:, :, :60].copy()
    before = images.copy()
    ghosts = [(center[0] - 5, center[1], 9, 0.5), (center[0] + 6, center[1] - 3, 4, 0.3), (0, 0, 2, 0.2)]
    angles = np.array([0.3, 1.2, 2.5], dtype=np.float32)
    expected = np.stack([fpixel.apply_lens_flare(image, center, ghosts, angles, 0.6, 3) for image in images])

    blurs = 0
    original_blur = cv2.GaussianBlur

    def counting_blur(*args, **kwargs):
        nonlocal blurs
        blurs += 1
        return original_blur(*args, **kwargs)

    monkeypatch.setattr(cv2, "GaussianBlur", counting_blur)
    result = A.LensFlare().apply_to_images(
        images,
        flare_center=center,
        ghosts=ghosts,
        starburst_angles=angles,
        starburst_intensity=0.6,
        bloom_radius=3,
    )

    assert blurs == 1 + 2  # one bloom blur and two ghosts with radius above 2, for the whole batch
    assert result.dtype == images.dtype
    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(images, before, strict=True)
    assert not np.shares_memory(result, images)


def test_lens_flare_batch_returns_unsupported_channel_counts_unchanged() -> None:
    images = np.random.default_rng(0).integers(0, 256, (3, 16, 16, 1), dtype=np.uint8)

    with pytest.warns(UserWarning):
        result = A.LensFlare().apply_to_images(
            images,
            flare_center=(4, 4),
            ghosts=[],
            starburst_angles=np.array([0.5], dtype=np.float32),
            starburst_intensity=0.5,
            bloom_radius=0,
        )

    assert result is images


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
@pytest.mark.parametrize("num_drops", [0, 1, 40])
@pytest.mark.parametrize("brightness", [1.0, 0.7])
def test_add_rain_images_matches_per_image_and_rasterizes_once(
    dtype, layout, num_drops, brightness, monkeypatch
) -> None:
    rng = np.random.default_rng(137)
    base = rng.integers(0, 256, (5, 48, 70, 3), dtype=np.uint8)
    if dtype != np.uint8:
        base = (base.astype(np.float32) / 255).astype(dtype)
    images = base[:, :, 4:-6] if layout == "strided" else base[:, :, :60].copy()
    before = images.copy()
    drops = np.column_stack((rng.integers(0, 60, num_drops), rng.integers(0, 48, num_drops))).astype(np.float64)
    args = (3.0, 12, 1, (200, 200, 200), 3, brightness, drops)
    expected = np.stack([fpixel.add_rain(image, *args) for image in images])

    polylines_calls = 0
    original = cv2.polylines

    def counting(*call_args, **call_kwargs):
        nonlocal polylines_calls
        polylines_calls += 1
        return original(*call_args, **call_kwargs)

    monkeypatch.setattr(cv2, "polylines", counting)
    result = fpixel.add_rain_images(images, *args)

    assert polylines_calls == (1 if num_drops else 0)
    assert result.dtype == images.dtype
    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(images, before, strict=True)
    assert not np.shares_memory(result, images)


def test_random_rain_batch_returns_unsupported_channel_counts_unchanged() -> None:
    images = np.random.default_rng(0).integers(0, 256, (3, 16, 16, 1), dtype=np.uint8)

    result = A.RandomRain().apply_to_images(images, slant=1.0, drop_length=5, rain_drops=np.zeros((1, 2)))

    assert result is images


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
@pytest.mark.parametrize(
    ("alpha", "num_particles"),
    [(0.08, 12), (0.3, 60), (0.9, 200), (1.0, 20), (0.0, 20), (0.02, 3000)],
)
def test_add_fog_images_matches_per_image_for_every_pixel_value(alpha, num_particles, layout, channels) -> None:
    rng = np.random.default_rng(137)
    height, width = 36, 44
    # every uint8 value appears in every channel; particles hang over all four borders and repeat their centers
    shape = (4, height, width + 8, channels)
    base = np.resize(np.arange(256, dtype=np.uint8), shape)
    images = base[:, :, 4:-4] if layout == "strided" else base[:, :, :width].copy()
    before = images.copy()
    positions = [
        (int(x), int(y))
        for x, y in zip(
            rng.integers(-6, width + 6, num_particles), rng.integers(-6, height + 6, num_particles), strict=True
        )
    ]
    positions[: num_particles // 4] = [positions[0]] * (num_particles // 4)
    radiuses = [int(r) for r in rng.integers(1, 9, num_particles)]
    expected = np.stack([fpixel.add_fog(image, 0.5, alpha / 0.5, positions, radiuses) for image in images])

    result = fpixel.add_fog_images(images, 0.5, alpha / 0.5, positions, radiuses)

    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(images, before, strict=True)
    assert not np.shares_memory(result, images)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_add_fog_images_matches_per_image_for_float_inputs(dtype) -> None:
    rng = np.random.default_rng(3)
    images = rng.random((3, 30, 40, 3)).astype(dtype)
    positions = [(5, 5), (20, 15), (39, 29), (20, 15)]
    radiuses = [4, 6, 5, 3]
    expected = np.stack([fpixel.add_fog(image, 0.7, 0.4, positions, radiuses) for image in images])

    result = fpixel.add_fog_images(images, 0.7, 0.4, positions, radiuses)

    np.testing.assert_array_equal(result, expected, strict=True)


def test_add_fog_images_rasterizes_each_particle_once_for_the_whole_batch(monkeypatch) -> None:
    images = np.random.default_rng(0).integers(0, 256, (6, 32, 32, 3), dtype=np.uint8)
    circle_calls = 0
    original = cv2.circle

    def counting(*args, **kwargs):
        nonlocal circle_calls
        circle_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cv2, "circle", counting)
    fpixel.add_fog_images(images, 0.5, 0.3, [(8, 8), (20, 20), (31, 0)], [3, 4, 2])

    assert circle_calls == 3


def test_fog_coverage_counts_widens_to_int32_beyond_uint16_particles() -> None:
    num_particles = np.iinfo(np.uint16).max + 1

    counts = fpixel.fog_coverage_counts((3, 3), [(1, 1)] * num_particles, [1] * num_particles)

    assert counts.dtype == np.int32
    assert counts[1, 1] == num_particles


def test_fog_blend_tables_stop_at_the_fixed_point() -> None:
    tables = fpixel.fog_blend_tables(0.5, max_count=1000)

    np.testing.assert_array_equal(tables[0], np.arange(256, dtype=np.uint8))
    assert len(tables) < 1000
    assert tables[-1, 255] == 255
    np.testing.assert_array_equal(fpixel.fog_blend_tables(0.0, max_count=5), tables[:1])


def test_random_fog_batch_returns_unsupported_channel_counts_unchanged() -> None:
    images = np.random.default_rng(0).integers(0, 256, (3, 16, 16, 1), dtype=np.uint8)

    result = A.RandomFog().apply_to_images(images, particle_positions=[(4, 4)], radiuses=[3], intensity=0.5)

    assert result is images


@pytest.mark.parametrize("shape", [(100, 100, 3), (100, 100, 1), (100, 100, 5)])
def test_fancy_pca_mean_preservation(shape):
    image = np.random.rand(*shape).astype(np.float32)
    alpha_vector = np.random.uniform(-0.1, 0.1, shape[-1])
    result = fpixel.fancy_pca(image, alpha_vector)
    np.testing.assert_almost_equal(np.mean(image), np.mean(result), decimal=4)


@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((100, 100, 3), np.uint8),
        ((100, 100, 3), np.float32),
        ((100, 100, 1), np.uint8),
        ((100, 100, 1), np.float32),
        ((100, 100, 5), np.float32),
    ],
)
def test_fancy_pca_zero_alpha(shape, dtype):
    image = np.random.randint(0, 256, shape).astype(dtype)
    if dtype == np.float32:
        image = image / 255.0

    alpha_vector = np.zeros(shape[-1])
    result = fpixel.fancy_pca(image, alpha_vector)

    np.testing.assert_array_equal(image, result)


@pytest.mark.parametrize(
    ("channels", "expected_hash"),
    [
        (1, "782589b0420c6c4c3da9edb8aa262c23bb6083be3cc8f2daa41a464518f69bd0"),
        (3, "a686ba8aa835095757718232e7b343a9bd2926aa13b0f85cc5f136b6d925cef8"),
        (5, "2bb1fa123dfe7a1d2e33f2436b9a5b303a4783a80891a6c4213fb1a4c8dee3e3"),
    ],
)
def test_slic_output_regression(channels, expected_hash):
    image = np.random.default_rng(137).integers(0, 256, (17, 23, channels), dtype=np.uint8)

    labels = fpixel.slic(image, n_segments=13)

    assert hashlib.sha256(labels.tobytes()).hexdigest() == expected_hash


def _reference_replace_segments_with_mean(image, segments, replace_samples):
    """The unique-based algorithm, kept as an independent oracle."""
    unique_labels = np.unique(segments)
    replace_start = 1 if unique_labels[0] == 0 else 0
    num_replaceable = len(unique_labels) - replace_start
    if num_replaceable == 0:
        return image.copy()
    num_labels = int(unique_labels[-1]) + 1
    replace_by_label = np.zeros(num_labels, dtype=bool)
    replace_by_label[unique_labels[replace_start:]] = np.resize(
        np.asarray(replace_samples, dtype=bool), num_replaceable
    )
    labels_flat = segments.reshape(-1)
    replace_mask = replace_by_label[labels_flat]
    result = image.copy()
    result_flat = result.reshape(-1, result.shape[-1])
    counts = np.bincount(labels_flat, minlength=num_labels)
    nonempty = counts > 0
    means = np.empty(num_labels, dtype=np.uint8)
    for channel in range(result.shape[-1]):
        sums = np.bincount(labels_flat, weights=result_flat[:, channel], minlength=num_labels)
        means[nonempty] = np.rint(sums[nonempty] / counts[nonempty]).astype(np.uint8)
        result_flat[replace_mask, channel] = means[labels_flat[replace_mask]]
    return result


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("kind", ["constant", "constant_zero", "sparse_ids", "dense_ids", "no_zero_with_gaps", "two"])
@pytest.mark.parametrize("replace_samples", [[True], [False], [True, False], [False, False, True], [True, True, False]])
def test_replace_segments_with_mean_matches_the_unique_based_algorithm(channels, kind, replace_samples):
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (24, 31, channels), dtype=np.uint8)
    segments = {
        "constant": np.full((24, 31), 7),
        "constant_zero": np.zeros((24, 31)),
        "sparse_ids": rng.choice(np.array([0, 3, 9, 40, 41]), (24, 31)),
        "dense_ids": rng.integers(0, 60, (24, 31)),
        "no_zero_with_gaps": rng.integers(1, 20, (24, 31)) * 2,
        "two": rng.random((24, 31)) > 0.5,
    }[kind].astype(np.int32)

    result = ftorchvision._replace_segments_with_mean(image, segments, replace_samples)

    expected = _reference_replace_segments_with_mean(image, segments, replace_samples)
    np.testing.assert_array_equal(result, expected, strict=True)
    assert result is not image
    assert not np.shares_memory(result, image)


def test_replace_segments_with_mean_skips_channel_sums_when_nothing_is_selected(monkeypatch):
    image = np.random.default_rng(137).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    segments = np.random.default_rng(1).integers(1, 9, (16, 16)).astype(np.int32)
    calls = []
    original = np.bincount

    def counting(*args, **kwargs):
        calls.append(kwargs.get("weights") is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "bincount", counting)

    result = ftorchvision._replace_segments_with_mean(image, segments, [False])

    np.testing.assert_array_equal(result, image)
    assert calls == [False]


def test_replace_segments_with_mean_counts_labels_once(monkeypatch):
    image = np.random.default_rng(137).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    segments = np.random.default_rng(1).integers(0, 9, (16, 16)).astype(np.int32)
    unique_calls = []
    unweighted = []
    original_unique, original_bincount = np.unique, np.bincount

    def counting_unique(*args, **kwargs):
        unique_calls.append(1)
        return original_unique(*args, **kwargs)

    def counting_bincount(*args, **kwargs):
        if kwargs.get("weights") is None:
            unweighted.append(1)
        return original_bincount(*args, **kwargs)

    monkeypatch.setattr(np, "unique", counting_unique)
    monkeypatch.setattr(np, "bincount", counting_bincount)

    ftorchvision._replace_segments_with_mean(image, segments, [True])

    assert unique_calls == []
    assert len(unweighted) == 1


def _slic_convergence_cases() -> dict[str, tuple[np.ndarray, int, float, int]]:
    rng = np.random.default_rng(137)
    return {
        "zero": (np.zeros((128, 128, 3), np.uint8), 100, 10.0, 10),
        "flat": (np.full((96, 120, 3), 200, np.uint8), 50, 10.0, 10),
        "noise": (rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), 100, 10.0, 10),
        "blocks": (
            np.kron(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8), np.ones((16, 16, 1), np.uint8)),
            64,
            20.0,
            30,
        ),
        "gray": (rng.integers(0, 256, (80, 100, 1), dtype=np.uint8), 30, 5.0, 10),
        "five": (rng.integers(0, 256, (60, 70, 5), dtype=np.uint8), 20, 10.0, 10),
        "float": (rng.random((64, 64, 3), dtype=np.float32), 16, 10.0, 10),
        "tiny": (rng.integers(0, 256, (7, 9, 3), dtype=np.uint8), 50, 10.0, 10),
    }


# Labels of the ten-iteration implementation that never stopped early.
_SLIC_FULL_ITERATION_HASHES = {
    "zero": "33d23ef9f044e7c35daed90f3857906aa906002e399cb3b910b3c2aec9b25f2d",
    "flat": "64b7b850d7d02fa60899eb086d0062558de844e45956b567d72729b0fb10e0ac",
    "noise": "251c6f211e867c480f07ca0257d249f6daf5e19e5c98fa27d46efd46b4a64b98",
    "blocks": "38c9d33e3d55b4963f9156b4e6529b7ef07b36b08613ec9831faf745565cde9b",
    "gray": "3a1989e399c55e7401b3636d09a9080b5763ede64043cd00e67ef71bdb8cd1fc",
    "five": "c7b52355bf5e0aaef99935b223a600472305cc2de74b8f70ff582e4b0936c5bf",
    "float": "0c5d848ce2f9e3fd96819dc4f5249ff14dd510b148184259f965cbc8ac6bc9b8",
    "tiny": "413d7cfd3a071c33af1045719d2d0224258fd3f637479c63f87efdea3fa4ec06",
}


@pytest.mark.parametrize("case", sorted(_SLIC_FULL_ITERATION_HASHES))
def test_slic_early_stop_keeps_the_full_iteration_labels(case):
    image, n_segments, compactness, max_iterations = _slic_convergence_cases()[case]

    labels = fpixel.slic(image, n_segments, compactness, max_iterations)

    assert hashlib.sha256(labels.tobytes()).hexdigest() == _SLIC_FULL_ITERATION_HASHES[case]


def test_slic_stops_updating_once_the_integer_centers_stabilize(monkeypatch):
    updates = []
    original = ftorchvision._update_slic_centers

    def counting(*args, **kwargs):
        updates.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ftorchvision, "_update_slic_centers", counting)
    cases = _slic_convergence_cases()

    fpixel.slic(cases["zero"][0], 100, 10.0, 10)
    stabilized_updates = len(updates)
    updates.clear()
    fpixel.slic(cases["noise"][0], 100, 10.0, 10)

    assert stabilized_updates <= 4
    assert len(updates) == 9


def test_slic_single_iteration_builds_no_coordinate_vectors(monkeypatch):
    sizes = []
    original = ftorchvision._slic_pixel_coordinates

    def recording(height, width, needed):
        result = original(height, width, needed)
        sizes.append(len(result[0]))
        return result

    monkeypatch.setattr(ftorchvision, "_slic_pixel_coordinates", recording)
    image = np.random.default_rng(137).integers(0, 256, (32, 32, 3), dtype=np.uint8)

    one = fpixel.slic(image, 10, 10.0, 1)
    two = fpixel.slic(image, 10, 10.0, 2)

    assert sizes == [0, 32 * 32]
    assert one.shape == two.shape == (32, 32)


@pytest.mark.parametrize("channels", [1, 3, 5])
def test_slic_handles_more_segments_than_pixels(channels):
    image = np.random.default_rng(137).integers(0, 256, (4, 4, channels), dtype=np.uint8)

    labels = fpixel.slic(image, n_segments=17)

    assert labels.shape == image.shape[:2]
    assert labels.dtype == np.int32
    assert np.all(labels >= 0)


@pytest.mark.parametrize("n_segments", [0, -1])
def test_slic_rejects_nonpositive_segment_count(n_segments):
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="n_segments must be positive"):
        fpixel.slic(image, n_segments=n_segments)


@pytest.mark.parametrize("shape", [(1, 32, 1), (24, 4, 3), (4, 24, 5)])
def test_slic_assigns_labels_for_narrow_images(shape):
    image = np.random.default_rng(137).integers(0, 256, shape, dtype=np.uint8)

    labels = fpixel.slic(image, n_segments=1)
    result = fpixel.superpixels(
        image,
        n_segments=1,
        replace_samples=[True],
        max_size=None,
        interpolation=cv2.INTER_NEAREST,
    )

    assert labels.shape == image.shape[:2]
    assert labels.dtype == np.int32
    assert np.all(labels >= 0)
    assert result.shape == image.shape
    assert result.dtype == image.dtype


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_superpixels_segment_mean_replacement(monkeypatch, channels, dtype):
    image_uint8 = np.arange(2 * 4 * channels, dtype=np.uint8).reshape(2, 4, channels)
    image = image_uint8 if dtype == np.uint8 else (image_uint8.astype(np.float32) / 255).astype(dtype)
    segments = np.array(
        [
            [0, 0, 2, 2],
            [5, 5, 9, 9],
        ],
        dtype=np.int32,
    )
    monkeypatch.setattr(ftorchvision, "slic", lambda image, n_segments, compactness: segments)

    result = fpixel.superpixels(
        image,
        n_segments=3,
        replace_samples=[True, False],
        max_size=None,
        interpolation=cv2.INTER_NEAREST,
    )

    expected_uint8 = image_uint8.copy()
    for segment_label in (2, 9):
        segment_mask = segments == segment_label
        expected_uint8[segment_mask] = np.rint(image_uint8[segment_mask].mean(axis=0)).astype(np.uint8)
    expected = expected_uint8 if dtype == np.uint8 else (expected_uint8.astype(np.float32) / 255).astype(dtype)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ["image_type", "quality", "shape", "expected_shape"],
    [
        # Test JPEG compression
        (".jpg", 80, (100, 100, 3), (100, 100, 3)),  # RGB image
        (".jpg", 10, (50, 50, 1), (50, 50, 1)),  # Grayscale image
        (".jpg", 90, (30, 30, 2), (30, 30, 2)),  # 2-channel image
        (".jpg", 70, (40, 40, 4), (40, 40, 4)),  # RGBA image
        (".jpg", 50, (60, 60, 5), (60, 60, 5)),  # 5-channel image
        # Test WebP compression
        (".webp", 80, (100, 100, 3), (100, 100, 3)),  # RGB image
        (".webp", 10, (50, 50, 1), (50, 50, 1)),  # Grayscale image
        (".webp", 90, (30, 30, 2), (30, 30, 2)),  # 2-channel image
        (".webp", 70, (40, 40, 4), (40, 40, 4)),  # RGBA image
        (".webp", 50, (60, 60, 5), (60, 60, 5)),  # 5-channel image
    ],
)
def test_image_compression_shapes(image_type, quality, shape, expected_shape):
    """Test that image_compression preserves input shapes."""
    image = np.random.randint(0, 256, shape, dtype=np.uint8)
    compressed = fpixel.image_compression(image, quality, image_type)
    assert compressed.shape == expected_shape
    assert compressed.dtype == np.uint8


def test_image_compression_channel_consistency():
    """Test that compression maintains channel independence for extra channels."""
    # Create image with 4 channels where last channel is constant
    image = np.random.randint(0, 256, (100, 100, 4), dtype=np.uint8)
    image[..., 3] = 128  # Constant alpha channel

    compressed = fpixel.image_compression(image, 80, ".jpg")

    # RGB channels should change due to compression
    assert not np.array_equal(image[..., :3], compressed[..., :3])
    # Alpha channel should remain constant
    np.testing.assert_array_equal(compressed[..., 3], 128)


@pytest.mark.parametrize("channels", [5, get_opencv_max_channels(), get_opencv_max_channels() + 1])
def test_multichannel_jpeg_matches_independent_channel_compression(channels: int) -> None:
    source = np.random.default_rng(137).integers(0, 256, (17, 23, channels), dtype=np.uint8)
    image = source[:, 2:-2]
    image.setflags(write=False)
    expected = np.dstack(
        [
            fpixel.image_compression(image[..., :3], 75, ".jpg"),
            *(fpixel.image_compression(image[..., index : index + 1], 75, ".jpg") for index in range(3, channels)),
        ]
    )

    result = fpixel.image_compression(image, 75, ".jpg")

    np.testing.assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize(
    ["image_type", "quality", "shape"],
    [
        # Test JPEG compression - only supports 1 and 3 channels
        (".jpg", 80, (100, 100, 3)),  # RGB image
        (".jpg", 10, (50, 50, 1)),  # Grayscale image
        # Test WebP compression - supports 1, 3, and 4 channels
        (".webp", 80, (100, 100, 3)),  # RGB image
        (".webp", 10, (50, 50, 1)),  # Grayscale image
        (".webp", 70, (40, 40, 4)),  # RGBA image
    ],
)
def test_image_compression_supported_shapes(image_type, quality, shape):
    """Test image_compression with supported channel counts."""
    image = np.random.randint(0, 256, shape, dtype=np.uint8)
    compressed = fpixel.image_compression(image, quality, image_type)
    assert compressed.shape == shape
    assert compressed.dtype == np.uint8


@pytest.mark.parametrize("image_type", [".jpg", ".webp"])
def test_image_compression_quality_with_patterns(image_type):
    """Test that lower quality results in more compression artifacts."""
    # Create an image with high frequency patterns that are sensitive to compression
    x = np.linspace(0, 10, 100)
    y = np.linspace(0, 10, 100)
    xx, yy = np.meshgrid(x, y)
    image = np.uint8(255 * (np.sin(xx) * np.sin(yy) + 1) / 2)
    image = np.stack([image] * 3, axis=-1)  # Convert to RGB

    high_quality = fpixel.image_compression(image, 100, image_type)
    low_quality = fpixel.image_compression(image, 10, image_type)

    high_diff = np.abs(image - high_quality).mean()
    low_diff = np.abs(image - low_quality).mean()

    assert low_diff > high_diff, f"Low quality diff ({low_diff}) should be greater than high quality diff ({high_diff})"


@pytest.mark.parametrize(
    "img, expected",
    [
        # Test with a normal RGB image
        (
            np.array(
                [[[50, 100, 150], [200, 250, 100]], [[100, 150, 200], [50, 100, 150]]],
                dtype=np.uint8,
            ),
            "non_constant",  # We expect the function to adjust contrast, so we check if it's not constant
        ),
        # Test with a constant channel image
        (
            np.array(
                [
                    [[100, 100, 100], [100, 100, 100]],
                    [[100, 100, 100], [100, 100, 100]],
                ],
                dtype=np.uint8,
            ),
            "constant",  # The output should remain constant
        ),
        # Test with a grayscale image
        (
            np.array([[50, 100], [150, 200]], dtype=np.uint8)[..., np.newaxis],
            "non_constant",  # Grayscale images should have contrast adjusted
        ),
        # Test with an evenly spaced image already using full intensity range
        (
            np.array([[0, 85], [170, 255]], dtype=np.uint8)[..., np.newaxis],
            "constant",  # Its histogram is already equalized
        ),
        # Test with an all-zero image
        (
            np.zeros((2, 2, 3), dtype=np.uint8),
            "constant",  # The output should remain constant
        ),
    ],
)
def test_auto_contrast(img, expected):
    result = fpixel.auto_contrast(img, cutoff=0, ignore=None, method="cdf")

    if expected == "constant":
        (
            np.testing.assert_array_equal(result, img),
            "The output should remain constant for constant input.",
        )
    elif expected == "non_constant":
        assert not np.all(
            result == img,
        ), "The output should change for non-constant input."


def test_auto_contrast_pil_zero_cutoff_single_channel_fast_path():
    img = np.array([[10, 20], [30, 40]], dtype=np.uint8)[..., np.newaxis]
    expected = np.array([[0, 85], [170, 255]], dtype=np.uint8)[..., np.newaxis]

    np.testing.assert_array_equal(fpixel.auto_contrast(img, cutoff=0, ignore=None, method="pil"), expected)


@pytest.mark.parametrize("method", ["cdf", "pil"])
def test_auto_contrast_multichannel_matches_per_channel(method):
    rng = np.random.default_rng(137)
    img = rng.integers(0, 256, (64, 64, 5), dtype=np.uint8)

    expected = np.concatenate(
        [
            fpixel.auto_contrast(img[..., channel_idx : channel_idx + 1], cutoff=0, ignore=None, method=method)
            for channel_idx in range(img.shape[2])
        ],
        axis=-1,
    )

    np.testing.assert_array_equal(fpixel.auto_contrast(img, cutoff=0, ignore=None, method=method), expected)


def test_auto_contrast_multichannel_lut_preserves_channel_dimension():
    rng = np.random.default_rng(137)
    img = rng.integers(0, 256, (512, 512, 1), dtype=np.uint8)

    result = fpixel.auto_contrast(img, cutoff=0, ignore=None, method="cdf")

    assert result.shape == img.shape
    assert result.dtype == img.dtype


@pytest.mark.parametrize(
    ["array", "value", "expected_shape", "expected_dtype", "expected_values"],
    [
        # Convert 2D to 3D for consistency with Compose output
        (
            np.zeros((10, 10, 1), dtype=np.uint8),  # array
            None,  # value
            (10, 10, 1),  # expected_shape
            np.uint8,  # expected_dtype
            None,  # expected_values - random, can't test exact values
        ),
        (
            np.zeros((10, 10, 1), dtype=np.uint8),
            128,
            (10, 10, 1),
            np.uint8,
            128,
        ),
        (
            np.zeros((10, 10, 1), dtype=np.float32),
            0.5,
            (10, 10, 1),
            np.float32,
            0.5,
        ),
        # 3D array tests
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            None,
            (10, 10, 3),
            np.uint8,
            None,
        ),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            128,
            (10, 10, 3),
            np.uint8,
            128,
        ),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            [128, 64, 32],
            (10, 10, 3),
            np.uint8,
            [128, 64, 32],
        ),
        (
            np.zeros((10, 10, 3), dtype=np.float32),
            [0.1, 0.2, 0.3],
            (10, 10, 3),
            np.float32,
            [0.1, 0.2, 0.3],
        ),
        # Edge cases
        (
            np.zeros((10, 10, 1), dtype=np.uint8),
            [128],
            (10, 10, 1),
            np.uint8,
            [128],
        ),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            np.array([128, 64, 32]),
            (10, 10, 3),
            np.uint8,
            [128, 64, 32],
        ),
        # 2-channel tests
        (
            np.zeros((10, 10, 2), dtype=np.uint8),
            None,
            (10, 10, 2),
            np.uint8,
            None,
        ),
        (
            np.zeros((10, 10, 2), dtype=np.uint8),
            128,
            (10, 10, 2),
            np.uint8,
            128,
        ),
        (
            np.zeros((10, 10, 2), dtype=np.uint8),
            [128, 64],
            (10, 10, 2),
            np.uint8,
            [128, 64],
        ),
        (
            np.zeros((10, 10, 2), dtype=np.float32),
            [0.1, 0.2],
            (10, 10, 2),
            np.float32,
            [0.1, 0.2],
        ),
    ],
)
def test_prepare_drop_values(array, value, expected_shape, expected_dtype, expected_values):
    rng = np.random.default_rng(42)
    result = fpixel.prepare_drop_values(array, value, rng)

    assert result.shape == expected_shape
    assert result.dtype == expected_dtype

    # Check values if not random
    if expected_values is not None:
        if isinstance(expected_values, (int, float)):
            np.testing.assert_array_equal(result, np.asarray(expected_values, dtype=result.dtype))
        else:
            # For per-channel values, check each channel separately
            for i, val in enumerate(expected_values):
                np.testing.assert_array_equal(result[..., i], np.asarray(val, dtype=result.dtype))


def test_prepare_drop_values_random():
    """Test that random values are within expected range."""
    rng = np.random.default_rng(42)

    # Test uint8 random values
    array_uint8 = np.zeros((10, 10, 3), dtype=np.uint8)
    result_uint8 = fpixel.prepare_drop_values(array_uint8, None, rng)
    assert np.all((result_uint8 >= 0) & (result_uint8 <= 255))

    # Test float32 random values
    array_float32 = np.zeros((10, 10, 3), dtype=np.float32)
    result_float32 = fpixel.prepare_drop_values(array_float32, None, rng)
    assert np.all((result_float32 >= 0.0) & (result_float32 <= 1.0))

    # Test that different channels get different random values
    assert not np.all(result_uint8[..., 0] == result_uint8[..., 1])


@pytest.mark.parametrize(
    ["shape", "per_channel", "dropout_prob", "expected_shape", "expected_properties"],
    [
        # Convert 2D to 3D for consistency with Compose output
        (
            (10, 10, 1),  # shape
            False,  # per_channel
            0.5,  # dropout_prob
            (10, 10, 1),  # expected_shape
            {"is_2d": False, "channels_same": True},  # expected_properties
        ),
        (
            (10, 10, 1),
            True,  # per_channel doesn't affect single channel
            0.5,
            (10, 10, 1),
            {"is_2d": False, "channels_same": True},
        ),
        # 3D array tests - shared mask across channels
        (
            (10, 10, 3),
            False,
            0.5,
            (10, 10, 3),
            {"is_2d": False, "channels_same": True},
        ),
        # 3D array tests - independent masks per channel
        (
            (10, 10, 3),
            True,
            0.5,
            (10, 10, 3),
            {"is_2d": False, "channels_same": False},
        ),
        # 2-channel tests - shared mask across channels
        (
            (10, 10, 2),
            False,
            0.5,
            (10, 10, 2),
            {"is_2d": False, "channels_same": True},
        ),
        # 2-channel tests - independent masks per channel
        (
            (10, 10, 2),
            True,
            0.5,
            (10, 10, 2),
            {"is_2d": False, "channels_same": False},
        ),
    ],
)
def test_get_drop_mask_shapes_and_properties(
    shape,
    per_channel,
    dropout_prob,
    expected_shape,
    expected_properties,
):
    rng = np.random.default_rng(42)
    mask = fpixel.get_drop_mask(shape, per_channel, dropout_prob, rng)

    assert mask.shape == expected_shape

    assert mask.dtype == bool

    # Check if mask is 2D or 3D
    assert (mask.ndim == 2) == expected_properties["is_2d"]

    # For 3D masks, check if channels are same or different
    if not expected_properties["is_2d"]:
        channels_same = all(np.array_equal(mask[..., 0], mask[..., i]) for i in range(1, mask.shape[-1]))
        assert channels_same == expected_properties["channels_same"]


@pytest.mark.parametrize(
    "dropout_prob",
    [0.0, 0.3, 0.7, 1.0],
)
def test_get_drop_mask_probabilities(dropout_prob):
    """Test that the proportion of True values matches dropout_prob."""
    shape = (100, 100, 3)  # Large shape for better statistics
    rng = np.random.default_rng(42)

    # Test both per_channel modes
    for per_channel in [False, True]:
        mask = fpixel.get_drop_mask(shape, per_channel, dropout_prob, rng)
        true_proportion = np.mean(mask)
        np.testing.assert_allclose(
            true_proportion,
            dropout_prob,
            rtol=0.1,  # Allow 10% relative tolerance due to randomness
        )


def test_get_drop_mask_reproducibility():
    """Test that the same random seed produces the same mask."""
    shape = (10, 10, 3)
    per_channel = True
    dropout_prob = 0.5

    # Generate two masks with same seed
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    mask1 = fpixel.get_drop_mask(shape, per_channel, dropout_prob, rng1)
    mask2 = fpixel.get_drop_mask(shape, per_channel, dropout_prob, rng2)

    # Check they're identical
    np.testing.assert_array_equal(mask1, mask2)

    # Generate mask with different seed
    rng3 = np.random.default_rng(43)
    mask3 = fpixel.get_drop_mask(shape, per_channel, dropout_prob, rng3)

    # Check it's different
    assert not np.array_equal(mask1, mask3)


def test_pixel_dropout_sequence_per_channel():
    """Test pixel dropout with sequence values and per_channel=True"""
    image = np.ones((10, 10, 3), dtype=np.uint8) * 255
    drop_values = (1, 2, 3)

    # With dropout_prob=1.0, drop_mask will be all True
    drop_mask = np.ones((10, 10, 3), dtype=bool)

    # Verify drop_mask is all True
    assert np.all(drop_mask)
    assert drop_mask.shape == image.shape

    # Prepare drop values
    prepared_values = fpixel.prepare_drop_values(image, drop_values, np.random.default_rng(42))

    # Verify prepared_values shape matches image
    assert prepared_values.shape == image.shape

    result = fpixel.pixel_dropout(image, drop_mask, prepared_values)

    # Each channel should be entirely filled with its corresponding value
    for channel_idx, expected_value in enumerate(drop_values):
        np.testing.assert_array_equal(
            result[:, :, channel_idx],
            expected_value,
            err_msg=(f"Channel {channel_idx} should be filled with value {expected_value}"),
        )


def test_pixel_dropout_shared_2d_mask_applies_to_all_channels():
    image = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    drop_mask = np.array(
        [
            [True, False, False, True],
            [False, True, False, False],
            [False, False, True, False],
        ],
    )

    result = fpixel.pixel_dropout(image, drop_mask, np.array(137, dtype=np.uint8))

    np.testing.assert_array_equal(result[drop_mask], np.full((4, 3), 137, dtype=np.uint8))
    np.testing.assert_array_equal(result[~drop_mask], image[~drop_mask])


def test_pixel_dropout_shared_2d_mask_broadcasts_to_image_batch():
    images = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
    drop_mask = np.array(
        [
            [True, False, False, True],
            [False, True, False, False],
            [False, False, True, False],
        ],
    )

    result = fpixel.pixel_dropout(images, drop_mask, np.array(137, dtype=np.uint8))

    np.testing.assert_array_equal(result[:, drop_mask], np.full((2, 4, 3), 137, dtype=np.uint8))
    np.testing.assert_array_equal(result[:, ~drop_mask], images[:, ~drop_mask])


@pytest.mark.parametrize("channels", [1, 3, 5])
def test_apply_salt_and_pepper_preserves_shape_and_values(channels):
    image = np.full((3, 4, channels), 100, dtype=np.uint8)
    salt_mask = np.zeros((3, 4), dtype=bool)
    pepper_mask = np.zeros((3, 4), dtype=bool)
    salt_mask[0, 1] = True
    pepper_mask[2, 3] = True

    result = fpixel.apply_salt_and_pepper(image, salt_mask, pepper_mask)

    assert result.shape == image.shape
    np.testing.assert_array_equal(result[0, 1], np.full(channels, 255, dtype=np.uint8))
    np.testing.assert_array_equal(result[2, 3], np.zeros(channels, dtype=np.uint8))
    np.testing.assert_array_equal(result[1, 1], image[1, 1])


@pytest.mark.parametrize("shape", [(2, 3, 4, 3), (2, 2, 3, 4, 3)])
def test_apply_salt_and_pepper_broadcasts_masks_to_batches_and_volumes(shape):
    image = np.full(shape, 137, dtype=np.uint8)
    salt_mask = np.zeros((3, 4), dtype=bool)
    pepper_mask = np.zeros((3, 4), dtype=bool)
    salt_mask[0, 1] = True
    pepper_mask[2, 3] = True

    result = fpixel.apply_salt_and_pepper(image, salt_mask, pepper_mask)

    assert result.shape == image.shape
    np.testing.assert_array_equal(result[..., 0, 1, :], np.full(shape[:-3] + (3,), 255, dtype=np.uint8))
    np.testing.assert_array_equal(result[..., 2, 3, :], np.zeros(shape[:-3] + (3,), dtype=np.uint8))
    np.testing.assert_array_equal(result[..., 1, 1, :], image[..., 1, 1, :])


def test_create_defocus_kernel_returns_independent_arrays():
    kernel = fblur.create_defocus_kernel(5, 0.3)
    kernel[0, 0] = 137

    fresh_kernel = fblur.create_defocus_kernel(5, 0.3)

    assert fresh_kernel[0, 0] != 137


def test_defocus_does_not_expose_cached_kernel_to_convolve_mutation(monkeypatch):
    def mutating_convolve(img, kernel):
        kernel[0, 0] = 137
        return img

    monkeypatch.setattr(fblur, "convolve", mutating_convolve)
    image = np.zeros((3, 3, 1), dtype=np.uint8)

    fblur.defocus(image, 5, 0.3)

    fresh_kernel = fblur.create_defocus_kernel(5, 0.3)
    assert fresh_kernel[0, 0] != 137


def test_prepare_drop_values_random_two_channels():
    """Test random value generation for 2-channel images."""
    rng = np.random.default_rng(42)

    # Test uint8 random values
    array_uint8 = np.zeros((10, 10, 2), dtype=np.uint8)
    result_uint8 = fpixel.prepare_drop_values(array_uint8, None, rng)
    assert result_uint8.shape == (10, 10, 2)
    assert np.all((result_uint8 >= 0) & (result_uint8 <= 255))

    # Test float32 random values
    array_float32 = np.zeros((10, 10, 2), dtype=np.float32)
    result_float32 = fpixel.prepare_drop_values(array_float32, None, rng)
    assert result_float32.shape == (10, 10, 2)
    assert np.all((result_float32 >= 0.0) & (result_float32 <= 1.0))

    # Test that channels get different values
    assert not np.all(result_uint8[..., 0] == result_uint8[..., 1])


@pytest.mark.parametrize(
    ["shape", "roughness"],
    [
        ((100, 100), 0.5),  # Standard square image
        ((200, 100), 0.5),  # Rectangular image
        ((50, 75), 0.5),  # Small irregular image
        ((100, 100), 0.1),  # Low roughness
        ((100, 100), 0.9),  # High roughness
    ],
)
def test_plasma_pattern_basic_properties(shape, roughness):
    """Test basic properties of generated plasma patterns."""
    rng = np.random.default_rng(42)
    pattern = fpixel.generate_plasma_pattern(shape, roughness, rng)

    assert pattern.shape == shape
    assert pattern.dtype == np.float32
    assert np.all(pattern >= 0)
    assert np.all(pattern <= 1)
    assert not np.allclose(pattern, pattern.mean())


@pytest.mark.parametrize("shape", [(3, 3), (11, 17), (224, 224), (225, 331)])
@pytest.mark.parametrize("roughness", [0.5, 3.0])
def test_plasma_pattern_matches_original_diamond_square(shape, roughness):
    reference_rng = np.random.default_rng(137)
    actual_rng = np.random.default_rng(137)
    reference = reference_rng.uniform(-1, 1, (3, 3)).astype(np.float32)
    step_count = (max(shape) - 2).bit_length() - 1
    for step in range(step_count):
        side = 2 * reference.shape[0] - 1
        noise_scale = np.float32(roughness**step)
        noise = reference_rng.uniform(-noise_scale, noise_scale, (side, side)).astype(np.float32)
        expanded = np.zeros_like(noise)
        expanded[::2, ::2] = reference + noise[::2, ::2]
        for kernel in (fpixel.DIAMOND_KERNEL, fpixel.SQUARE_KERNEL):
            interpolation = cv2.filter2D(expanded, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            expanded += (interpolation + noise) * (interpolation > 0)
        reference = cv2.normalize(expanded, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    expected = cv2.normalize(reference[: shape[0], : shape[1]], None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F).clip(
        0, 1
    )

    result = fpixel.generate_plasma_pattern(shape, roughness, actual_rng)

    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32), strict=True)
    assert actual_rng.bit_generator.state == reference_rng.bit_generator.state


@pytest.mark.parametrize(
    ["seed1", "seed2", "should_be_different"],
    [
        (42, 42, False),  # Same seed should produce same pattern
        (42, 43, True),  # Different seeds should produce different patterns
    ],
)
def test_plasma_pattern_reproducibility(seed1, seed2, should_be_different):
    """Test reproducibility of plasma patterns with same/different seeds."""
    shape = (100, 100)
    roughness = 0.5

    # Generate two patterns with given seeds
    pattern1 = fpixel.generate_plasma_pattern(shape, roughness, np.random.default_rng(seed1))
    pattern2 = fpixel.generate_plasma_pattern(shape, roughness, np.random.default_rng(seed2))

    if should_be_different:
        assert not np.allclose(pattern1, pattern2)
    else:
        np.testing.assert_allclose(pattern1, pattern2, rtol=1e-5, atol=1e-8, equal_nan=False)


def test_plasma_pattern_statistical_properties():
    """Test statistical properties of generated plasma patterns."""
    shape = (200, 200)
    roughness = 0.5
    rng = np.random.default_rng(42)

    pattern = fpixel.generate_plasma_pattern(shape, roughness, rng)

    # Test mean is approximately 0.5 (center of range)
    assert 0.3 <= pattern.mean() <= 0.7  # Wider bounds to account for randomness

    # Test standard deviation is reasonable
    assert 0.05 <= pattern.std() <= 0.35

    # Test distribution is roughly symmetric
    median = np.median(pattern)
    assert 0.3 <= median <= 0.7  # Wider bounds to account for randomness


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("num_channels", [1, 5])
@pytest.mark.parametrize("batch_size", [1, 4, 8])
@pytest.mark.parametrize(
    ("brightness_factor", "contrast_factor"),
    [(0.0, 0.0), (0.19, 0.0), (0.0, -0.23), (0.19, -0.23)],
)
def test_apply_plasma_brightness_contrast_batch_matches_per_image(
    dtype,
    num_channels,
    batch_size,
    brightness_factor,
    contrast_factor,
):
    rng = np.random.default_rng(137 + num_channels + batch_size)
    shape = (batch_size, 9, 11, num_channels)
    if dtype == np.uint8:
        images = rng.integers(0, 256, shape, dtype=np.uint8)
    else:
        images = rng.random(shape, dtype=np.float32)
    images_before = images.copy()
    plasma_pattern = rng.random(shape[1:3], dtype=np.float32)

    actual = fpixel.apply_plasma_brightness_contrast_batch(
        images,
        brightness_factor,
        contrast_factor,
        plasma_pattern,
    )
    expected = np.stack(
        [
            fpixel.apply_plasma_brightness_contrast(
                image,
                brightness_factor,
                contrast_factor,
                plasma_pattern,
            )
            for image in images
        ],
    )

    assert actual.shape == images.shape
    assert actual.dtype == images.dtype
    assert actual.flags.c_contiguous
    assert actual.flags.writeable
    assert not np.shares_memory(actual, images)
    np.testing.assert_array_equal(images, images_before)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_apply_plasma_brightness_contrast_batch_preserves_empty_identity(dtype):
    images = np.empty((0, 9, 11, 3), dtype=dtype)
    plasma_pattern = np.zeros((9, 11), dtype=np.float32)

    result = fpixel.apply_plasma_brightness_contrast_batch(images, 0.19, -0.23, plasma_pattern)

    assert result is images


@pytest.mark.parametrize(
    ("dtype", "batch_size", "brightness_factor", "contrast_factor", "expected_route"),
    [
        (np.uint8, 0, 0.19, -0.23, None),
        (np.float32, 0, 0.19, -0.23, None),
        *[(dtype, batch_size, 0.0, 0.0, None) for dtype in (np.uint8, np.float32) for batch_size in (1, 2, 4, 8, 16)],
        (np.uint8, 1, 0.19, -0.23, "single"),
        *[(np.uint8, batch_size, 0.19, -0.23, "loop") for batch_size in (2, 3, 4, 5, 8, 16)],
        (np.float32, 1, 0.19, -0.23, "single"),
        *[(np.float32, batch_size, 0.19, -0.23, "dedicated") for batch_size in (2, 3, 4)],
        *[(np.float32, batch_size, 0.19, -0.23, "loop") for batch_size in (5, 8, 16)],
    ],
)
def test_apply_plasma_brightness_contrast_batch_routes_by_dtype_and_batch_size(
    monkeypatch,
    dtype,
    batch_size,
    brightness_factor,
    contrast_factor,
    expected_route,
):
    calls = []

    def dedicated(images, *args):
        calls.append("dedicated")
        return images.copy()

    def loop(images, *args):
        calls.append("loop")
        return images.copy()

    def single(image, *args):
        calls.append("single")
        return image.copy()

    monkeypatch.setattr(fillumination, "_apply_plasma_brightness_contrast_dedicated", dedicated)
    monkeypatch.setattr(fillumination, "_apply_plasma_brightness_contrast_loop", loop)
    monkeypatch.setattr(fillumination, "apply_plasma_brightness_contrast", single)
    images = np.zeros((batch_size, 9, 11, 3), dtype=dtype)
    plasma_pattern = np.zeros((9, 11), dtype=np.float32)

    fpixel.apply_plasma_brightness_contrast_batch(
        images,
        brightness_factor,
        contrast_factor,
        plasma_pattern,
    )

    assert calls == ([] if expected_route is None else [expected_route])


@pytest.mark.parametrize(
    (
        "batch_size",
        "height",
        "width",
        "num_channels",
        "contrast_factor",
        "expected_route",
    ),
    [
        (2, 1024, 1024, 5, 0.0, "per_image"),
        (3, 1024, 1024, 5, 0.0, "per_image"),
        (4, 1024, 1024, 5, 0.0, "per_image"),
        (5, 1024, 1024, 5, 0.0, "loop"),
        (4, 512, 512, 5, 0.0, "loop"),
        (4, 1024, 1024, 4, 0.0, "loop"),
        (4, 1024, 1024, 5, -0.23, "loop"),
    ],
)
def test_apply_plasma_brightness_contrast_batch_routes_high_resolution_uint8_brightness_only(
    monkeypatch,
    batch_size,
    height,
    width,
    num_channels,
    contrast_factor,
    expected_route,
):
    calls = []

    def per_image(images, *args):
        calls.append("per_image")
        return images

    def loop(images, *args):
        calls.append("loop")
        return images

    monkeypatch.setattr(fillumination, "_apply_plasma_brightness_contrast_per_image", per_image)
    monkeypatch.setattr(fillumination, "_apply_plasma_brightness_contrast_loop", loop)
    images = np.zeros((batch_size, height, width, num_channels), dtype=np.uint8)
    plasma_pattern = np.zeros((height, width), dtype=np.float32)

    fpixel.apply_plasma_brightness_contrast_batch(images, 0.19, contrast_factor, plasma_pattern)

    assert calls == [expected_route]


def test_apply_plasma_brightness_contrast_batch_per_image_route_preserves_output_contract(monkeypatch):
    rng = np.random.default_rng(137)
    source = rng.integers(0, 256, (2, 7, 18, 5), dtype=np.uint8)
    images = source[:, :, ::2]
    images.setflags(write=False)
    images_before = images.copy()
    plasma_pattern = rng.random(images.shape[1:3], dtype=np.float32)
    monkeypatch.setattr(fillumination, "_PLASMA_UINT8_BRIGHTNESS_ONLY_PER_IMAGE_MIN_PIXELS", 1)

    result = fpixel.apply_plasma_brightness_contrast_batch(images, 0.19, 0.0, plasma_pattern)
    expected = np.stack(
        [fpixel.apply_plasma_brightness_contrast(image, 0.19, 0.0, plasma_pattern) for image in images],
    )

    assert result.shape == images.shape
    assert result.dtype == images.dtype
    assert result.flags.c_contiguous
    assert result.flags.writeable
    assert not np.shares_memory(result, images)
    np.testing.assert_array_equal(images, images_before)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "dtype",
    [
        np.uint8,
        np.float16,
        np.float32,
        pytest.param(np.dtype(np.float16).newbyteorder("S"), id="swapped-float16"),
        pytest.param(np.dtype(np.float32).newbyteorder("S"), id="swapped-float32"),
    ],
)
@pytest.mark.parametrize("num_channels", [1, 3, 5])
def test_finish_plasma_brightness_contrast_batch_clips_before_conversion(dtype, num_channels):
    work = np.tile(np.array([-0.25, 0.125, 0.75, 1.25], dtype=np.float32).reshape(1, 4, 1), (2, 1, num_channels))
    values = [0, 32, 191, 255] if dtype == np.uint8 else [0, 0.125, 0.75, 1]
    expected = np.tile(np.array(values, dtype=dtype).reshape(1, 4, 1), (2, 1, num_channels))

    result = fillumination._finish_plasma_brightness_contrast_batch(work, np.dtype(dtype))

    assert result.dtype == dtype
    assert result.flags.c_contiguous
    assert result.flags.writeable
    np.testing.assert_array_equal(result, expected)


def test_plasma_brightness_contrast_zero_effect_clips_all_half_encodings():
    images = np.arange(65536, dtype=np.uint16).view(np.float16).reshape(4, 64, 256, 1)
    original_bits = images.view(np.uint16).copy()
    pattern = np.zeros((64, 256), dtype=np.float32)
    expected = np.clip(images, 0, 1)

    with np.errstate(all="raise"):
        result = fpixel.apply_plasma_brightness_contrast_batch(images, 0, 0, pattern)

    finite_or_infinite = ~np.isnan(images)
    assert result.dtype == np.float16
    np.testing.assert_array_equal(
        result[finite_or_infinite].view(np.uint16), expected[finite_or_infinite].view(np.uint16)
    )
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    np.testing.assert_array_equal(images.view(np.uint16), original_bits)


@pytest.mark.parametrize(
    "dtype",
    [
        np.uint8,
        np.float16,
        np.float32,
        pytest.param(np.dtype(np.float16).newbyteorder("S"), id="swapped-float16"),
        pytest.param(np.dtype(np.float32).newbyteorder("S"), id="swapped-float32"),
    ],
)
@pytest.mark.parametrize("num_channels", [1, 5])
@pytest.mark.parametrize("layout", ["strided", "fortran"])
def test_apply_plasma_brightness_contrast_batch_zero_effect_returns_semantic_copy(dtype, num_channels, layout):
    shape = (2, 7, 18, num_channels)
    if dtype == np.uint8:
        source = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    else:
        source = np.linspace(-0.25, 1.25, num=np.prod(shape), dtype=dtype).reshape(shape)
    images = source[:, :, ::2] if layout == "strided" else np.asfortranarray(source)
    images.setflags(write=False)
    images_before = images.copy()
    plasma_pattern = np.zeros(images.shape[1:3], dtype=np.float32)

    result = fpixel.apply_plasma_brightness_contrast_batch(images, 0.0, 0.0, plasma_pattern)
    expected = np.clip(images, 0.0, 1.0) if dtype != np.uint8 else images

    assert result.shape == images.shape
    assert result.dtype == images.dtype
    assert result.flags.c_contiguous
    assert result.flags.writeable
    assert not np.shares_memory(result, images)
    np.testing.assert_array_equal(images, images_before)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ["hist", "min_intensity", "max_intensity", "max_value", "method", "expected_output"],
    [
        # Test PIL method with simple range
        (
            np.array([1, 1, 1]),  # Simple histogram
            0,
            2,  # min/max intensities
            255,  # max value
            "pil",
            np.array([0, 128, 255]),  # Expected LUT for first 3 values
        ),
        # Test CDF method with simple range
        (
            np.array([1, 1, 1]),  # Equal distribution
            0,
            2,  # min/max intensities
            255,  # max value
            "cdf",
            np.array([0, 128, 255]),  # Expected LUT for first 3 values
        ),
        # Test empty histogram with PIL method
        (
            np.zeros(256),  # Empty histogram
            0,
            255,
            255,
            "pil",
            np.arange(256, dtype=np.uint8),  # Should return identity LUT
        ),
        # Test empty histogram with CDF method
        (
            np.zeros(256),
            0,
            255,
            255,
            "cdf",
            np.arange(256, dtype=np.uint8),  # Should return identity LUT
        ),
        # Test single value histogram with PIL method
        (
            np.array([0, 10, 0]),  # Single non-zero value
            1,
            1,
            255,
            "pil",
            np.zeros(256, dtype=np.uint8),  # Should map everything to 0
        ),
        # Test narrow range with PIL method
        (
            np.array([0, 1, 1, 1, 0]),
            1,
            3,
            255,
            "pil",
            np.array([0, 0, 128, 255, 255, *[255] * (256 - 5)]),  # Linear scaling
        ),
    ],
)
def test_create_contrast_lut(
    hist: np.ndarray,
    min_intensity: int,
    max_intensity: int,
    max_value: int,
    method: str,
    expected_output: np.ndarray,
):
    """Test create_contrast_lut function with various inputs."""
    # If hist is smaller than 256, pad it
    if len(hist) < 256:
        hist = np.pad(hist, (0, 256 - len(hist)))

    lut = fpixel.create_contrast_lut(
        hist=hist,
        min_intensity=min_intensity,
        max_intensity=max_intensity,
        max_value=max_value,
        method=method,
    )

    # Basic checks
    assert isinstance(lut, np.ndarray)
    assert lut.dtype == np.uint8
    assert lut.shape == (256,)
    assert np.all(lut >= 0)
    assert np.all(lut <= max_value)

    # Check if first few values match expected
    np.testing.assert_array_equal(
        lut[: len(expected_output)],
        expected_output[: len(expected_output)],
    )


def test_create_contrast_lut_properties():
    """Test mathematical properties of the lookup tables."""
    hist = np.random.randint(0, 100, 256)
    max_value = 255

    # Test monotonicity for PIL method
    lut_pil = fpixel.create_contrast_lut(
        hist=hist,
        min_intensity=50,
        max_intensity=200,
        max_value=max_value,
        method="pil",
    )
    assert np.all(np.diff(lut_pil) >= 0), "PIL LUT should be monotonically increasing"

    # Test CDF method preserves relative frequencies
    lut_cdf = fpixel.create_contrast_lut(
        hist=hist,
        min_intensity=50,
        max_intensity=200,
        max_value=max_value,
        method="cdf",
    )
    assert np.all(np.diff(lut_cdf) >= 0), "CDF LUT should be monotonically increasing"


@pytest.mark.parametrize(
    ["hist", "cutoff", "expected"],
    [
        # Test with no cutoff
        (
            np.array([0, 1, 1, 1, 0]),  # Simple histogram
            0,
            (1, 3),  # Should return first and last non-zero indices
        ),
        # Test with empty histogram
        (
            np.zeros(256),
            0,
            (0, 0),  # Should return (0, 0) for empty histogram
        ),
        # Test with single value histogram
        (
            np.array([0, 10, 0, 0]),
            0,
            (1, 1),  # Should return same index for single peak
        ),
        # Test with 20% cutoff
        (
            np.array([10, 10, 10, 10, 10]),  # Uniform histogram
            20,
            (1, 3),  # Should cut 20% from each end
        ),
        # Test with 50% cutoff
        (
            np.array([10, 10, 10, 10, 10]),
            50,
            (2, 2),  # Should converge to middle
        ),
        # Test with asymmetric histogram
        (
            np.array([50, 10, 10, 10, 20]),  # More weight on edges
            20,
            (0, 3),  # Bin 4 is removed by the cut, bin 0 keeps pixels
        ),
        # Test with all pixels in one bin
        (
            np.array([0, 100, 0, 0]),
            10,
            (1, 1),  # Should return the peak location
        ),
    ],
)
def test_get_histogram_bounds(hist: np.ndarray, cutoff: float, expected: tuple[int, int]):
    """Test get_histogram_bounds with various histogram shapes and cutoffs."""
    min_intensity, max_intensity = fpixel.get_histogram_bounds(hist, cutoff)

    assert isinstance(min_intensity, int)
    assert isinstance(max_intensity, int)
    assert min_intensity <= max_intensity
    assert min_intensity >= 0
    assert max_intensity < len(hist)
    assert (min_intensity, max_intensity) == expected


def test_get_histogram_bounds_keeps_bin_with_pixels_above_cut():
    """The lower bound stays on the bin where the cut ends (issue #751)."""
    hist = np.zeros(256)
    hist[[10, 20, 30]] = 100
    assert fpixel.get_histogram_bounds(hist, 1) == (10, 30)


def test_get_histogram_bounds_full_cutoff_collapses():
    """A cutoff that consumes every pixel collapses the bounds instead of keeping the full range."""
    hist = np.array([50, 10, 10, 10, 20])
    assert fpixel.get_histogram_bounds(hist, 100) == (2, 2)


def test_get_histogram_bounds_properties():
    """Test mathematical and logical properties of the bounds."""
    np.random.seed(42)  # For reproducibility
    hist = np.random.randint(0, 100, 256)

    cutoffs = [0, 10, 25, 49]
    previous_range = 256

    for cutoff in cutoffs:
        min_intensity, max_intensity = fpixel.get_histogram_bounds(hist, cutoff)

        # Range should decrease as cutoff increases
        current_range = max_intensity - min_intensity + 1
        assert current_range <= previous_range, f"Range should decrease with increasing cutoff. Cutoff: {cutoff}"
        previous_range = current_range

        # Verify percentage of pixels included
        if cutoff > 0:
            pixels_before_min = hist[:min_intensity].sum()
            total_pixels = hist.sum()

            expected_cut = total_pixels * cutoff / 100
            relative_error = abs(pixels_before_min - expected_cut) / expected_cut
            assert relative_error <= 0.1, f"Lower bound cut incorrect for cutoff {cutoff}"


def test_get_histogram_bounds_edge_cases():
    """Test edge cases for get_histogram_bounds."""
    # Test with all zeros except edges
    hist = np.zeros(256)
    hist[0] = hist[-1] = 100
    min_intensity, max_intensity = fpixel.get_histogram_bounds(hist, 0)
    assert (min_intensity, max_intensity) == (0, 255)

    # Test with single non-zero value
    hist = np.zeros(256)
    hist[128] = 100
    min_intensity, max_intensity = fpixel.get_histogram_bounds(hist, 0)
    assert min_intensity == max_intensity == 128

    # Test with constant histogram and 25% cutoff
    hist = np.ones(256)
    min_intensity, max_intensity = fpixel.get_histogram_bounds(hist, 25)
    # With uniform distribution, should cut 25% from each end
    assert min_intensity == 64  # 256 * 0.25
    assert max_intensity == 191  # 256 * 0.75 - 1


def test_get_histogram_bounds_numerical_stability():
    """Test numerical stability with very large and small values."""
    # Test with very large values
    hist = np.ones(256) * 1e6
    min_intensity, max_intensity = fpixel.get_histogram_bounds(hist, 10)
    # With uniform distribution, should cut 10% from each end
    assert min_intensity == 25  # 256 * 0.10
    assert max_intensity == 230  # 256 * 0.90 - 1


@pytest.mark.parametrize(
    ["img", "intensity", "angle", "expected"],
    [
        # Test horizontal gradient (0 degrees)
        (
            np.array([[100, 100], [100, 100]], dtype=np.uint8),
            0.2,
            0,
            np.array([[100, 151], [100, 151]], dtype=np.uint8),
        ),
        # Test vertical gradient (90 degrees)
        (
            np.array([[100, 100], [100, 100]], dtype=np.uint8),
            0.2,
            90,
            np.array([[100, 100], [151, 151]], dtype=np.uint8),
        ),
        # Test RGB image
        (
            np.array([[[100, 150, 200], [100, 150, 200]]], dtype=np.uint8),
            0.1,
            0,
            np.array([[[100, 150, 200], [126, 176, 226]]], dtype=np.uint8),
        ),
        # Test float32 image
        (
            np.array([[0.5, 0.5]], dtype=np.float32),
            0.2,
            0,
            np.array([[0.5, 0.7]], dtype=np.float32),
        ),
        # Test negative intensity
        (
            np.array([[100, 100]], dtype=np.uint8),
            -0.2,
            0,
            np.array([[100, 49]], dtype=np.uint8),
        ),
        # Test 45 degree angle
        (
            np.array([[100, 100], [100, 100]], dtype=np.uint8),
            0.2,
            45,
            np.array([[100, 126], [126, 151]], dtype=np.uint8),
        ),
        # Test minimal intensity
        (
            np.array([[100, 100]], dtype=np.uint8),
            0.01,
            0,
            np.array([[100, 103]], dtype=np.uint8),
        ),
        # Test small intensity
        (
            np.array([[100, 100]], dtype=np.uint8),
            0.05,
            0,
            np.array([[100, 113]], dtype=np.uint8),
        ),
        # Test medium intensity
        (
            np.array([[100, 100]], dtype=np.uint8),
            0.15,
            0,
            np.array([[100, 138]], dtype=np.uint8),
        ),
        # Test diagonal with small intensity
        (
            np.array([[100, 100], [100, 100]], dtype=np.uint8),
            0.05,
            45,
            np.array([[100, 106], [106, 113]], dtype=np.uint8),
        ),
    ],
)
def test_apply_linear_illumination(img, intensity, angle, expected):
    result = fpixel.apply_linear_illumination(img.copy(), intensity, angle)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1)


@pytest.mark.parametrize(
    ["shape", "dtype"],
    [
        ((100, 100), np.uint8),
        ((100, 100), np.float16),
        ((100, 100), np.float32),
        ((100, 100, 3), np.uint8),
        ((100, 100, 3), np.float16),
        ((100, 100, 3), np.float32),
        ((50, 75, 4), np.uint8),  # RGBA
    ],
)
def test_apply_linear_illumination_shapes(shape, dtype):
    """Test that function works with different image shapes and dtypes."""
    img = np.random.rand(*shape).astype(dtype)
    if dtype == np.uint8:
        img = (img * 255).astype(dtype)

    result = fpixel.apply_linear_illumination(img.copy(), intensity=0.1, angle=45)

    assert result.shape == img.shape
    assert result.dtype == img.dtype


@pytest.mark.parametrize("angle", [0, 45, 90, 180, 270, 360])
def test_apply_linear_illumination_angles(angle):
    """Test different angles produce expected gradient directions."""
    img = np.full((50, 50), 100, dtype=np.uint8)
    result = fpixel.apply_linear_illumination(img.copy(), intensity=0.2, angle=angle)

    # Check that the gradient exists (image is not uniform)
    assert not np.all(result == result[0, 0])


def test_apply_linear_illumination_preserves_range():
    """Test that the function preserves the valid range of values."""
    # Test uint8 range
    img_uint8 = np.array([[0, 128, 255]], dtype=np.uint8)
    result_uint8 = fpixel.apply_linear_illumination(img_uint8.copy(), intensity=0.2, angle=0)
    assert result_uint8.min() >= 0
    assert result_uint8.max() <= 255

    # Test float32 range [0, 1]
    img_float = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    result_float = fpixel.apply_linear_illumination(img_float.copy(), intensity=0.2, angle=0)
    assert result_float.min() >= 0
    assert result_float.max() <= 1.0


def test_apply_linear_illumination_preserves_input():
    """Test that the function doesn't modify input array."""
    img = np.array([[100, 200]], dtype=np.uint8)
    img_copy = img.copy()

    _ = fpixel.apply_linear_illumination(img, intensity=0.1, angle=0)

    np.testing.assert_array_equal(img, img_copy)


def test_apply_linear_illumination_symmetry():
    """Test that opposite angles produce inverse effects."""
    img = np.full((10, 10), 100, dtype=np.uint8)

    result1 = fpixel.apply_linear_illumination(img.copy(), intensity=0.2, angle=0)
    result2 = fpixel.apply_linear_illumination(img.copy(), intensity=0.2, angle=180)

    # Opposite ramps sum to one full signed-intensity offset.
    np.testing.assert_allclose(result1 + result2, 251, rtol=1e-5, atol=1)


@pytest.mark.parametrize(
    ["height", "width", "angle", "expected"],
    [
        # Test horizontal gradient (0 degrees)
        (2, 2, 0, np.array([[0, 1], [0, 1]], dtype=np.float32)),
        # Test vertical gradient (90 degrees)
        (2, 2, 90, np.array([[0, 0], [1, 1]], dtype=np.float32)),
        # Test diagonal gradient (45 degrees)
        (2, 2, 45, np.array([[0, 0.5], [0.5, 1]], dtype=np.float32)),
        # Test diagonal gradient (135 degrees)
        (2, 2, 135, np.array([[0.5, 0], [1, 0.5]], dtype=np.float32)),
    ],
)
def test_create_directional_gradient(height, width, angle, expected):
    gradient = fpixel.create_directional_gradient(height, width, angle)
    np.testing.assert_allclose(gradient, expected, atol=1e-15)


def test_gradient_range():
    """Test that gradient values are always in [0, 1] range."""
    for angle in [0, 45, 90, 135, 180, 225, 270, 315]:
        gradient = fpixel.create_directional_gradient(10, 10, angle)
        assert gradient.min() >= 0 - 1e-7
        assert gradient.max() <= 1 + 1e-7


@pytest.mark.parametrize("corner", [0, 1, 2, 3])
@pytest.mark.parametrize("intensity", [-0.2, 0.2])
def test_create_corner_illumination_gradient_matches_distance_transform(corner, intensity):
    height, width = 13, 17
    corners = [(0, 0), (0, width - 1), (height - 1, width - 1), (height - 1, 0)]
    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[corners[corner]] = 0
    expected = cv2.distanceTransform(
        mask,
        distanceType=cv2.DIST_L2,
        maskSize=cv2.DIST_MASK_PRECISE,
        dstType=cv2.CV_32F,
    )
    cv2.multiply(expected, -intensity / np.sqrt(height * height + width * width), dst=expected)
    cv2.add(expected, 1, dst=expected)

    result = fpixel.create_corner_illumination_gradient(height, width, intensity, corner)

    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)


def test_create_corner_illumination_gradient_zero_intensity_returns_ones():
    height, width = 13, 17
    expected = np.ones((height, width), dtype=np.float32)

    results = [fpixel.create_corner_illumination_gradient(height, width, 0.0, corner) for corner in range(4)]

    for result in results:
        assert result.shape == (height, width)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, expected)
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])


@pytest.mark.parametrize(
    ["corner", "intensity", "expected_corner"],
    [
        # Test each corner with positive intensity (brightening)
        (0, 0.2, (0, 0)),  # top-left is brightest
        (1, 0.2, (0, 9)),  # top-right is brightest
        (2, 0.2, (9, 9)),  # bottom-right is brightest
        (3, 0.2, (9, 0)),  # bottom-left is brightest
        # Test with negative intensity (darkening)
        (0, -0.2, (9, 9)),  # top-left is darkest, opposite corner is brightest
        (1, -0.2, (9, 0)),  # top-right is darkest, opposite corner is brightest
        (2, -0.2, (0, 0)),  # bottom-right is darkest, opposite corner is brightest
        (3, -0.2, (0, 9)),  # bottom-left is darkest, opposite corner is brightest
    ],
)
def test_corner_illumination_brightest_point(corner, intensity, expected_corner):
    """Test that the illumination pattern has maximum intensity at the correct corner."""
    image = np.full((10, 10), 0.5, dtype=np.float32)

    result = fpixel.apply_corner_illumination(image, intensity, corner)

    # Find the brightest point
    actual_corner = np.unravel_index(np.argmax(result), result.shape)

    assert actual_corner == expected_corner


@pytest.mark.parametrize(
    ["shape", "dtype"],
    [
        ((10, 10), np.float32),  # grayscale float32
        ((10, 10), np.uint8),  # grayscale uint8
        ((10, 10, 3), np.float32),  # RGB float32
        ((10, 10, 3), np.uint8),  # RGB uint8
        # Removed single channel test case as it's not supported
    ],
)
def test_corner_illumination_preserves_shape_and_type(shape, dtype):
    """Test that the output maintains the input shape and dtype."""
    image = np.ones(shape, dtype=dtype)
    if dtype == np.uint8:
        image *= 255

    result = fpixel.apply_corner_illumination(image, intensity=0.2, corner=0)

    assert result.shape == shape
    assert result.dtype == dtype


@pytest.mark.parametrize("intensity", [-0.2, 0, 0.2])
def test_corner_illumination_intensity_range(intensity):
    """Test that the output values stay within valid range."""
    image_zeros = np.zeros((10, 10), dtype=np.float32)
    image_ones = np.ones((10, 10), dtype=np.float32)

    result_zeros = fpixel.apply_corner_illumination(image_zeros, intensity, corner=0)
    result_ones = fpixel.apply_corner_illumination(image_ones, intensity, corner=0)

    # Check that values stay in valid range
    assert np.all(result_zeros >= 0)
    assert np.all(result_zeros <= 1)
    assert np.all(result_ones >= 0)
    assert np.all(result_ones <= 1)


def test_corner_illumination_identity_zero_intensity():
    """Test that zero intensity returns the input image unchanged."""
    image = np.random.rand(10, 10).astype(np.float32)

    result = fpixel.apply_corner_illumination(image, intensity=0, corner=0)

    np.testing.assert_array_almost_equal(result, image, decimal=2)


@pytest.mark.parametrize("corner", [0, 1, 2, 3])
def test_corner_illumination_symmetry(corner):
    """Test that the illumination pattern is symmetric around the corner."""
    image = np.ones((11, 11), dtype=np.float32)  # Odd dimensions for clear center

    result = fpixel.apply_corner_illumination(image, intensity=0.2, corner=corner)

    # Get distances from corner to test symmetry
    if corner == 0:  # top-left
        d1 = result[0, 1]  # one step right
        d2 = result[1, 0]  # one step down
    elif corner == 1:  # top-right
        d1 = result[0, -2]  # one step left
        d2 = result[1, -1]  # one step down
    elif corner == 2:  # bottom-right
        d1 = result[-1, -2]  # one step left
        d2 = result[-2, -1]  # one step up
    else:  # bottom-left
        d1 = result[-1, 1]  # one step right
        d2 = result[-2, 0]  # one step up

    np.testing.assert_almost_equal(d1, d2)


def test_corner_illumination_multichannel_consistency():
    """Test that all channels are modified identically for RGB images."""
    image = np.ones((10, 10, 3), dtype=np.float32)

    result = fpixel.apply_corner_illumination(image, intensity=0.2, corner=0)

    np.testing.assert_array_almost_equal(result[..., 0], result[..., 1])
    np.testing.assert_array_almost_equal(result[..., 1], result[..., 2])


@pytest.mark.parametrize(
    ["center", "intensity", "sigma", "expected_brightest"],
    [
        # Test different centers with positive intensity (brightening)
        ((0.5, 0.5), 0.2, 0.25, (5, 5)),  # center
        ((0.0, 0.0), 0.2, 0.25, (0, 0)),  # top-left
        ((1.0, 0.0), 0.2, 0.25, (0, 9)),  # top-right
        ((1.0, 1.0), 0.2, 0.25, (9, 9)),  # bottom-right
        ((0.0, 1.0), 0.2, 0.25, (9, 0)),  # bottom-left
        # Test with negative intensity (darkening)
        ((0.5, 0.5), -0.2, 0.25, (0, 0)),  # center is darkest, corners brightest
        # Test different sigma values
        ((0.5, 0.5), 0.2, 0.1, (5, 5)),  # narrow gaussian
        ((0.5, 0.5), 0.2, 0.5, (5, 5)),  # wide gaussian
    ],
)
def test_gaussian_illumination_brightest_point(center, intensity, sigma, expected_brightest):
    """Test that the brightest point is at the expected location."""
    image = np.full((10, 10), 0.5, dtype=np.float32)

    result = fpixel.apply_gaussian_illumination(image, intensity, center, sigma)

    # Find the brightest point
    actual_brightest = np.unravel_index(np.argmax(result), result.shape)

    assert actual_brightest == expected_brightest


@pytest.mark.parametrize(
    ["shape", "dtype"],
    [
        ((10, 10), np.float32),  # grayscale float32
        ((10, 10), np.uint8),  # grayscale uint8
        ((10, 10, 3), np.float32),  # RGB float32
        ((10, 10, 3), np.uint8),  # RGB uint8
    ],
)
def test_gaussian_illumination_preserves_shape_and_type(shape, dtype):
    """Test that output maintains input shape and dtype."""
    image = np.ones(shape, dtype=dtype)
    if dtype == np.uint8:
        image *= 255

    result = fpixel.apply_gaussian_illumination(
        image,
        intensity=0.2,
        center=(0.5, 0.5),
        sigma=0.25,
    )

    assert result.shape == shape
    assert result.dtype == dtype


def test_gaussian_illumination_zero_intensity():
    """Test that zero intensity returns unchanged image."""
    image = np.random.rand(10, 10).astype(np.float32)
    result = fpixel.apply_gaussian_illumination(
        image,
        intensity=0.0,
        center=(0.5, 0.5),
        sigma=0.25,
    )

    np.testing.assert_array_equal(result, image)


def test_gaussian_illumination_symmetry():
    """Test that the gaussian pattern is symmetric around the center."""
    size = 11  # Odd size for exact center
    image = np.full((size, size), 0.5, dtype=np.float32)

    # Calculate exact pixel center
    center = ((size - 1) / (size * 2), (size - 1) / (size * 2))  # This gives exact center pixel

    result = fpixel.apply_gaussian_illumination(
        image,
        intensity=0.2,
        center=center,
        sigma=0.25,
    )

    # Get middle indices
    mid = size // 2
    radius = 3  # Test fewer pixels around center for stability

    # Check horizontal symmetry with tolerance
    center_row = result[mid]
    np.testing.assert_allclose(
        center_row[mid - radius : mid],  # Left of center
        np.flip(center_row[mid + 1 : mid + radius + 1]),  # Right of center
        rtol=1e-4,  # Increased relative tolerance
        atol=1e-3,  # Absolute tolerance
        equal_nan=False,
        err_msg=(
            f"Horizontal asymmetry:\n"
            f"Left:  {center_row[mid - radius : mid]}\n"
            f"Right: {np.flip(center_row[mid + 1 : mid + radius + 1])}"
        ),
    )

    # Check vertical symmetry with tolerance
    center_col = result[:, mid]
    np.testing.assert_allclose(
        center_col[mid - radius : mid],  # Above center
        np.flip(center_col[mid + 1 : mid + radius + 1]),  # Below center
        rtol=1e-4,  # Increased relative tolerance
        atol=1e-3,  # Absolute tolerance
        equal_nan=False,
        err_msg=(
            f"Vertical asymmetry:\n"
            f"Above: {center_col[mid - radius : mid]}\n"
            f"Below: {np.flip(center_col[mid + 1 : mid + radius + 1])}"
        ),
    )


@pytest.mark.parametrize("intensity", [-0.2, 0.2])
def test_gaussian_illumination_multichannel_consistency(intensity):
    """Test that all channels are modified identically for RGB images."""
    image = np.ones((10, 10, 3), dtype=np.float32)
    result = fpixel.apply_gaussian_illumination(
        image,
        intensity=intensity,
        center=(0.5, 0.5),
        sigma=0.25,
    )

    np.testing.assert_allclose(result[..., 0], result[..., 1], rtol=1e-5, atol=1e-8, equal_nan=False)
    np.testing.assert_allclose(result[..., 1], result[..., 2], rtol=1e-5, atol=1e-8, equal_nan=False)


@pytest.mark.parametrize(
    "spots",
    [
        ((0.4, 0.5, 0.25, 0.1), (0.6, 0.5, 0.25, 0.15)),
        ((0.4, 0.5, 0.25, -0.1), (0.6, 0.5, 0.25, -0.15)),
        ((0.4, 0.5, 0.25, 0.15), (0.6, 0.5, 0.25, -0.1)),
    ],
)
def test_gaussian_illumination_spots_multiply_overlapping_fields(spots):
    image = np.full((31, 29), 0.5, dtype=np.float32)
    expected_gradient = np.ones(image.shape, dtype=np.float32)
    for center_x, center_y, sigma, intensity in spots:
        spot_gradient = fpixel.create_gaussian_illumination_gradient(
            *image.shape,
            intensity,
            (center_x, center_y),
            sigma,
        )
        np.multiply(expected_gradient, spot_gradient, out=expected_gradient)

    actual_gradient = fpixel.create_gaussian_illumination_gradient_from_spots(*image.shape, spots)
    actual = fpixel.apply_gaussian_illumination_spots(image, spots)

    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=1e-6, atol=1e-7, equal_nan=False)
    np.testing.assert_allclose(actual, image * expected_gradient, rtol=1e-6, atol=1e-7, equal_nan=False)


@pytest.mark.parametrize(
    ["sigma", "expected_pattern"],
    [
        (0.1, "narrow"),  # Narrow gaussian should have steeper falloff
        (0.5, "wide"),  # Wide gaussian should have gradual falloff
    ],
)
def test_gaussian_illumination_sigma(sigma, expected_pattern):
    """Test that sigma controls the spread of the gaussian pattern."""
    image = np.full((10, 10), 0.5, dtype=np.float32)
    result = fpixel.apply_gaussian_illumination(
        image,
        intensity=0.2,
        center=(0.5, 0.5),
        sigma=sigma,
    )

    # Compare center value to midpoint value
    center_val = result[5, 5]
    mid_val = result[5, 7]
    diff = center_val - mid_val

    if expected_pattern == "narrow":
        assert diff > 0.05  # Reduced threshold for steeper falloff
    else:
        assert diff < 0.05  # Reduced threshold for gradual falloff

    # Additional check: narrow should have larger difference than wide
    result_wide = fpixel.apply_gaussian_illumination(
        image,
        intensity=0.2,
        center=(0.5, 0.5),
        sigma=0.5,
    )
    wide_diff = result_wide[5, 5] - result_wide[5, 7]

    if expected_pattern == "narrow":
        assert diff > wide_diff  # Narrow should have steeper falloff than wide


@pytest.mark.parametrize(
    [
        "img",
        "slant",
        "drop_length",
        "drop_width",
        "drop_color",
        "blur_value",
        "brightness_coefficient",
        "rain_drops",
        "expected_shape",
    ],
    [
        # Test basic functionality with small image
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            5,
            3,
            1,
            (200, 200, 200),
            3,
            0.7,
            np.array([(2, 2)]),
            (10, 10, 3),
        ),
        # Test with no rain drops
        (
            np.zeros((20, 20, 3), dtype=np.uint8),
            5,
            3,
            1,
            (200, 200, 200),
            3,
            0.7,
            np.array([]).reshape(0, 2),
            (20, 20, 3),
        ),
        # Test with multiple rain drops
        (
            np.zeros((30, 30, 3), dtype=np.uint8),
            -5,
            5,
            2,
            (255, 255, 255),
            5,
            0.8,
            np.array([(5, 5), (10, 10), (15, 15)]),
            (30, 30, 3),
        ),
    ],
)
def test_add_rain_shape_and_type(
    img,
    slant,
    drop_length,
    drop_width,
    drop_color,
    blur_value,
    brightness_coefficient,
    rain_drops,
    expected_shape,
):
    result = fpixel.add_rain(
        img,
        slant,
        drop_length,
        drop_width,
        drop_color,
        blur_value,
        brightness_coefficient,
        rain_drops,
    )
    assert result.shape == expected_shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("brightness_coefficient", [0.5, 0.7, 1.0])
def test_add_rain_brightness(brightness_coefficient):
    """Test that brightness coefficient correctly affects image brightness"""
    img = np.full((20, 20, 3), 100, dtype=np.uint8)
    rain_drops = np.array([(5, 5)])

    result = fpixel.add_rain(
        img=img,
        slant=5,
        drop_length=3,
        drop_width=1,
        drop_color=(200, 200, 200),
        blur_value=3,
        brightness_coefficient=brightness_coefficient,
        rain_drops=rain_drops,
    )

    original_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    result_hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)

    if brightness_coefficient < 1.0:
        # For darkening coefficients, brightness should decrease
        assert np.mean(result_hsv[:, :, 2]) < np.mean(original_hsv[:, :, 2])
        np.testing.assert_allclose(
            np.mean(result_hsv[:, :, 2]) / np.mean(original_hsv[:, :, 2]),
            brightness_coefficient,
            rtol=0.1,  # Allow 10% tolerance due to rounding and blur effects
        )
    else:
        # For brightness_coefficient = 1.0, brightness might slightly increase
        # due to bright rain drops and blur, but shouldn't change dramatically
        np.testing.assert_allclose(
            np.mean(result_hsv[:, :, 2]) / np.mean(original_hsv[:, :, 2]),
            1.0,
            rtol=0.1,  # Allow 10% tolerance
        )


def test_add_rain_drops_visibility():
    """Test that rain drops are actually visible in the output"""
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    rain_drops = np.array([(5, 5)])
    drop_color = (255, 255, 255)

    result = fpixel.add_rain(
        img=img,
        slant=0,
        drop_length=5,
        drop_width=1,
        drop_color=drop_color,
        blur_value=1,  # Minimal blur to check drop visibility
        brightness_coefficient=1.0,  # No brightness change
        rain_drops=rain_drops,
    )

    # Check if any pixels have the rain drop color
    assert np.any(result > 0)


def test_add_rain_preserves_input():
    """Test that the function doesn't modify the input image"""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img_copy = img.copy()

    fpixel.add_rain(
        img=img,
        slant=5,
        drop_length=3,
        drop_width=1,
        drop_color=(200, 200, 200),
        blur_value=3,
        brightness_coefficient=0.7,
        rain_drops=np.array([(5, 5)]),
    )

    np.testing.assert_array_equal(img, img_copy)


@pytest.mark.parametrize(
    "shape,color,intensity,expected_shape",
    [
        # Test different image sizes
        ((100, 100), np.array([1.0, 1.0, 1.0]), 1.0, (100, 100, 3)),
        ((200, 300), np.array([0.5, 0.5, 0.5]), 0.8, (200, 300, 3)),
        # Test different image shapes
        ((50, 75), np.array([0.7, 0.7, 0.7]), 0.6, (50, 75, 3)),
        ((480, 640), np.array([0.9, 0.9, 0.9]), 0.9, (480, 640, 3)),
    ],
)
def test_rain_params_shapes(shape, color, intensity, expected_shape):
    """Test that output shapes are correct for different input configurations."""
    liquid_layer = np.random.normal(0.65, 0.3, size=shape)

    result = fpixel.get_rain_params(liquid_layer, color, intensity)

    assert "drops" in result
    assert result["drops"].shape == expected_shape


@pytest.mark.parametrize(
    "intensity,color",
    [
        (0.0, np.array([1.0, 1.0, 1.0])),  # Zero intensity
        (1.0, np.array([0.0, 0.0, 0.0])),  # Black color
        (0.5, np.array([0.5, 0.5, 0.5])),  # Gray color
        (0.8, np.array([1.0, 0.0, 0.0])),  # Red color
    ],
)
def test_rain_params_intensity_and_color(intensity, color):
    """Test that intensity and color are correctly applied."""
    shape = (100, 100)
    liquid_layer = np.random.normal(0.65, 0.3, size=shape)

    result = fpixel.get_rain_params(liquid_layer, color, intensity)

    # Check that values are in valid range [0, 1]
    assert np.all(result["drops"] >= 0)
    assert np.all(result["drops"] <= 1)

    # Check that maximum value respects intensity
    assert np.max(result["drops"]) <= intensity + 1e-6  # Add small epsilon for floating point comparison


@pytest.mark.parametrize(
    "liquid_layer",
    [
        np.zeros((100, 100)),  # All zeros
        np.ones((100, 100)),  # All ones
        np.random.normal(0.65, 0.3, (100, 100)),  # Random normal
    ],
)
def test_rain_params_different_inputs(liquid_layer):
    """Test function behavior with different types of input layers."""
    color = np.array([1.0, 1.0, 1.0])
    intensity = 1.0

    result = fpixel.get_rain_params(liquid_layer, color, intensity)

    assert isinstance(result["drops"], np.ndarray)
    assert result["drops"].dtype == np.float32


def test_rain_params_deterministic():
    """Test that function produces same output for same input."""
    shape = (100, 100)
    liquid_layer = np.random.normal(0.65, 0.3, size=shape)
    color = np.array([1.0, 1.0, 1.0])
    intensity = 1.0

    result1 = fpixel.get_rain_params(liquid_layer.copy(), color, intensity)
    result2 = fpixel.get_rain_params(liquid_layer.copy(), color, intensity)

    np.testing.assert_array_almost_equal(result1["drops"], result2["drops"])


def test_rain_params_visual_pattern():
    """Test that the rain pattern has expected characteristics."""
    shape = (100, 100)
    liquid_layer = np.random.normal(0.65, 0.3, size=shape)
    color = np.array([1.0, 1.0, 1.0])
    intensity = 1.0

    result = fpixel.get_rain_params(liquid_layer, color, intensity)
    drops = result["drops"]

    # Check that we have some variation in the pattern
    assert drops.std() > 0

    # Check that we have some zero and non-zero values (rain drops)
    assert np.sum(drops > 0) > 0
    assert np.sum(drops == 0) > 0


def test_rain_params_zero_input():
    """Test that zero input produces valid output without NaN values."""
    shape = (100, 100)
    liquid_layer = np.zeros(shape)  # All zeros input
    color = np.array([1.0, 1.0, 1.0])
    intensity = 1.0

    result = fpixel.get_rain_params(liquid_layer, color, intensity)

    # Check there are no NaN values
    assert not np.any(np.isnan(result["drops"]))
    # Check output is all zeros for zero input
    np.testing.assert_array_equal(result["drops"], 0)


def test_rain_params_small_input():
    """Test that very small input values produce valid output."""
    shape = (100, 100)
    liquid_layer = np.full(shape, 1e-10)  # Very small values
    color = np.array([1.0, 1.0, 1.0])
    intensity = 1.0

    result = fpixel.get_rain_params(liquid_layer, color, intensity)

    # Check there are no NaN values
    assert not np.any(np.isnan(result["drops"]))
    # Check values are in valid range
    assert np.all(result["drops"] >= 0)
    assert np.all(result["drops"] <= 1)


@pytest.mark.parametrize(
    "shape,color,cutout_threshold,sigma,intensity,expected_shape",
    [
        # Test different image sizes
        ((100, 100), np.array([0.2, 0.4, 0.6]), 0.5, 2.0, 0.8, (100, 100, 3)),
        ((200, 300), np.array([0.1, 0.2, 0.3]), 0.6, 1.5, 0.7, (200, 300, 3)),
        # Test different parameters
        ((50, 75), np.array([0.3, 0.3, 0.3]), 0.4, 3.0, 0.9, (50, 75, 3)),
        ((480, 640), np.array([0.4, 0.4, 0.4]), 0.7, 2.5, 0.6, (480, 640, 3)),
    ],
)
def test_mud_params_shapes(shape, color, cutout_threshold, sigma, intensity, expected_shape):
    """Test output shapes for different input configurations."""
    liquid_layer = np.random.normal(0.65, 0.3, size=shape)

    result = fpixel.get_mud_params(liquid_layer, color, cutout_threshold, sigma, intensity, np.random.default_rng(137))

    assert "mud" in result and "non_mud" in result
    assert result["mud"].shape == expected_shape
    assert result["non_mud"].shape == expected_shape


@pytest.mark.parametrize(
    "intensity,color,cutout_threshold",
    [
        (0.3, np.array([0.2, 0.2, 0.2]), 0.5),  # Low intensity
        (0.8, np.array([0.0, 0.0, 0.0]), 0.6),  # Black color
        (1.0, np.array([0.5, 0.5, 0.5]), 0.7),  # Gray color
        (0.9, np.array([0.8, 0.4, 0.2]), 0.4),  # Brown color
    ],
)
def test_mud_params_intensity_and_color(intensity, color, cutout_threshold):
    """Test intensity and color application."""
    shape = (100, 100)
    liquid_layer = np.random.normal(0.65, 0.3, size=shape)
    sigma = 2.0

    result = fpixel.get_mud_params(liquid_layer, color, cutout_threshold, sigma, intensity, np.random.default_rng(137))

    # Check value ranges
    assert np.all(result["mud"] >= 0)
    assert np.all(result["mud"] <= 1)
    assert np.all(result["non_mud"] >= 0)
    assert np.all(result["non_mud"] <= 1)

    # Check that actual intensity is reasonable
    max_effect = np.max(result["mud"])
    max_color = np.max(color)

    # Expected effect should be proportional to both intensity and color
    expected_max = intensity * max_color
    expected_min = 0.8 * expected_max  # Allow 20% tolerance for numerical effects

    if max_color > 0:
        assert max_effect >= expected_min, (
            f"Maximum effect ({max_effect:.3f}) is less than expected minimum ({expected_min:.3f}) "
            f"for intensity={intensity}, color={color}"
        )
    else:
        # For black color, expect no effect
        assert max_effect == 0, f"Expected no effect for black color, got {max_effect:.3f}"


def test_minimum_effect_coverage():
    """Test that minimum effect coverage is maintained."""
    shape = (100, 100)
    liquid_layer = np.zeros(shape)  # Should trigger minimum coverage logic
    color = np.array([0.2, 0.4, 0.6])
    cutout_threshold = 0.9  # High threshold to force adjustment
    sigma = 2.0
    intensity = 0.8

    result = fpixel.get_mud_params(liquid_layer, color, cutout_threshold, sigma, intensity, np.random.default_rng(137))

    # Check that we have some non-zero effect
    mud_coverage = np.sum(result["mud"] > 0) / result["mud"].size
    assert mud_coverage >= 0.1  # At least 10% coverage


def test_threshold_adjustment():
    """Test automatic threshold adjustment."""
    shape = (100, 100)
    liquid_layer = np.random.normal(0.3, 0.1, size=shape)  # Values mostly below threshold
    color = np.array([0.2, 0.4, 0.6])
    cutout_threshold = 0.8  # High threshold to force adjustment
    sigma = 2.0
    intensity = 0.8

    result = fpixel.get_mud_params(liquid_layer, color, cutout_threshold, sigma, intensity, np.random.default_rng(137))

    # Should have some effect despite high threshold
    assert np.sum(result["mud"] > 0) > 0


def test_blur_effect():
    """Test that Gaussian blur is properly applied."""
    shape = (100, 100)
    liquid_layer = np.zeros(shape)
    liquid_layer[40:60, 40:60] = 1  # Create a square
    color = np.array([0.2, 0.4, 0.6])
    cutout_threshold = 0.5
    sigma = 2.0
    intensity = 0.8

    result = fpixel.get_mud_params(liquid_layer, color, cutout_threshold, sigma, intensity, np.random.default_rng(137))

    # Blurring should create gradients - check that we have intermediate values
    mud = result["mud"][:, :, 0]  # Take first channel
    assert np.sum((mud > 0) & (mud < np.max(mud))) > 0


def test_deterministic():
    """Test function produces same output for same input."""
    shape = (100, 100)
    liquid_layer = np.random.normal(0.65, 0.3, size=shape)
    color = np.array([0.2, 0.4, 0.6])
    cutout_threshold = 0.5
    sigma = 2.0
    intensity = 0.8

    result1 = fpixel.get_mud_params(
        liquid_layer.copy(),
        color,
        cutout_threshold,
        sigma,
        intensity,
        np.random.default_rng(137),
    )
    result2 = fpixel.get_mud_params(
        liquid_layer.copy(),
        color,
        cutout_threshold,
        sigma,
        intensity,
        np.random.default_rng(137),
    )

    np.testing.assert_array_almost_equal(result1["mud"], result2["mud"])
    np.testing.assert_array_almost_equal(result1["non_mud"], result2["non_mud"])


@pytest.fixture
def random_state():
    return np.random.RandomState(42)


@pytest.mark.parametrize(
    ["height", "width", "n_iter"],
    [
        (100, 100, 50),  # Small square image
        (200, 100, 100),  # Rectangle image
        (50, 50, 200),  # Small image, more iterations
    ],
)
def test_simple_nmf_shape(height, width, n_iter, random_state):
    # Create synthetic H&E-like data
    img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    od = -np.log((img.reshape((-1, 3)).astype(np.float32) + 1) / 256)

    # Our implementation
    nmf = fmedical.SimpleNMF(n_iter=n_iter)
    concentrations, colors = nmf.fit_transform(od)

    assert concentrations.shape == (height * width, 2)
    assert colors.shape == (2, 3)

    assert np.all(concentrations >= 0)
    assert np.all(colors >= 0)

    # Check unit norm constraint on colors
    np.testing.assert_allclose(
        np.sum(colors**2, axis=1),
        np.ones(2),
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    ["height", "width"],
    [
        (100, 100),  # Square image
        (200, 100),  # Rectangle image
    ],
)
def test_simple_nmf_against_sklearn(height, width, random_state):
    # Create synthetic H&E-like data
    img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    od = -np.log((img.reshape((-1, 3)).astype(np.float32) + 1) / 256)

    # Our implementation
    our_nmf = fmedical.SimpleNMF(n_iter=100)
    our_concentrations, our_colors = our_nmf.fit_transform(od)

    # Sklearn implementation
    sklearn_nmf = NMF(
        n_components=2,
        init="random",
        random_state=42,
        max_iter=100,
    )
    sklearn_concentrations = sklearn_nmf.fit_transform(od)
    sklearn_colors = sklearn_nmf.components_

    # Reconstruction error comparison
    our_reconstruction = np.dot(our_concentrations, our_colors)
    sklearn_reconstruction = np.dot(sklearn_concentrations, sklearn_colors)

    our_error = np.mean((od - our_reconstruction) ** 2)
    sklearn_error = np.mean((od - sklearn_reconstruction) ** 2)

    # Our error should be within a reasonable factor of sklearn's
    assert our_error <= 2 * sklearn_error


@pytest.fixture
def synthetic_he_image():
    """Create synthetic H&E-like image with known stain vectors."""
    # Define synthetic H&E stain vectors (simplified but realistic)
    h_vector = np.array([0.65, 0.70, 0.29])  # Hematoxylin (purple)
    e_vector = np.array([0.07, 0.99, 0.11])  # Eosin (pink)
    stain_matrix = np.vstack([h_vector, e_vector])

    # Create synthetic concentrations with distinct regions
    height, width = 100, 100
    h_concentration = np.zeros((height, width))
    e_concentration = np.zeros((height, width))

    # Hematoxylin-rich region (top half)
    h_concentration[:50, :] = np.random.uniform(0.5, 1.0, (50, width))
    e_concentration[:50, :] = np.random.uniform(0, 0.5, (50, width))

    # Eosin-rich region (bottom half)
    h_concentration[50:, :] = np.random.uniform(0, 0.5, (50, width))
    e_concentration[50:, :] = np.random.uniform(0.5, 1.0, (50, width))

    # Add background region (top-left corner)
    h_concentration[:20, :20] = 0
    e_concentration[:20, :20] = 0

    concentrations = np.stack([h_concentration, e_concentration], axis=-1)
    optical_density = np.dot(concentrations, stain_matrix)
    img = np.exp(-optical_density) * 255
    return img.astype(np.uint8), stain_matrix, concentrations


@pytest.mark.parametrize(
    ["normalizer_class", "kwargs"],
    [
        (fmedical.VahadaneNormalizer, {}),
        (fmedical.MacenkoNormalizer, {"angular_percentile": 99}),
    ],
)
def test_normalizer_output_shape(normalizer_class, kwargs, synthetic_he_image):
    """Test that normalizers produce correctly shaped output."""
    img = synthetic_he_image[0]
    normalizer = normalizer_class(**kwargs)
    normalizer.fit(img)

    assert normalizer.stain_matrix_target.shape == (2, 3)
    assert np.all(normalizer.stain_matrix_target >= 0)
    np.testing.assert_allclose(
        np.sum(normalizer.stain_matrix_target**2, axis=1),
        np.ones(2),
        rtol=1e-5,
        atol=1e-8,
        equal_nan=False,
    )


@pytest.mark.parametrize(
    ["normalizer_class", "kwargs", "angle_tolerance"],
    [
        (fmedical.VahadaneNormalizer, {}, 46),  # 46 allows for NMF numerical noise
        (fmedical.MacenkoNormalizer, {"angular_percentile": 99}, 45),
    ],
)
def test_normalizer_stain_separation(normalizer_class, kwargs, angle_tolerance, synthetic_he_image):
    """Test that normalizers correctly separate H&E stains."""
    img, stain_matrix, _ = synthetic_he_image  # Unpack 3 values
    normalizer = normalizer_class(**kwargs)
    normalizer.fit(img)

    # Calculate angles between true and estimated stain vectors
    for i in range(2):
        cos_angle = np.dot(normalizer.stain_matrix_target[i], stain_matrix[i])
        cos_angle /= np.linalg.norm(normalizer.stain_matrix_target[i])
        cos_angle /= np.linalg.norm(stain_matrix[i])
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        angle_degrees = np.degrees(angle)
        assert angle_degrees < angle_tolerance


def test_macenko_recovers_known_stain_vectors():
    rng = np.random.default_rng(137)
    hematoxylin = np.array([0.5626, 0.7201, 0.4062])
    eosin = np.array([0.2159, 0.8012, 0.5581])
    stain_matrix = np.stack([hematoxylin / np.linalg.norm(hematoxylin), eosin / np.linalg.norm(eosin)])
    pixel_count = 256 * 256
    concentrations = np.stack(
        [rng.gamma(2.0, 0.35, pixel_count), rng.gamma(2.0, 0.30, pixel_count)],
        axis=1,
    )
    optical_density = concentrations @ stain_matrix + rng.normal(0, 0.01, (pixel_count, 3))
    image = np.clip(255 * np.exp(-optical_density), 0, 255).astype(np.uint8).reshape(256, 256, 3)

    normalizer = fmedical.MacenkoNormalizer()
    normalizer.fit(image)

    cosine_angles = np.sum(normalizer.stain_matrix_target * stain_matrix, axis=1)
    angles = np.degrees(np.arccos(np.clip(np.abs(cosine_angles), -1, 1)))
    assert np.all(angles < 5)


@pytest.mark.parametrize(
    "angular_percentile",
    [0, 50, 90, 99, 99.9],
)
def test_macenko_angular_percentile(angular_percentile, synthetic_he_image):
    """Test MacenkoNormalizer with different angular percentiles."""
    img = synthetic_he_image[0]
    normalizer = fmedical.MacenkoNormalizer(
        angular_percentile=angular_percentile,
    )
    normalizer.fit(img)

    assert normalizer.stain_matrix_target.shape == (2, 3)
    assert np.all(normalizer.stain_matrix_target >= 0)


@pytest.mark.parametrize(
    ["scale_factors", "shift_values", "expected_changes"],
    [
        # Increase H only
        (
            np.array([2.0, 1.0], dtype=np.float32),
            np.array([0.0, 0.0], dtype=np.float32),
            {"h_change": "increase", "e_change": "stable"},
        ),
        # Decrease both
        (
            np.array([0.5, 0.5], dtype=np.float32),
            np.array([0.0, 0.0], dtype=np.float32),
            {"h_change": "decrease", "e_change": "decrease"},
        ),
    ],
)
def test_stain_augmentation_effects(synthetic_he_image, scale_factors, shift_values, expected_changes):
    """Test that augmentation produces expected changes in stain intensities."""
    img, stain_matrix = synthetic_he_image[:2]

    # Ensure stain_matrix is float32
    stain_matrix = stain_matrix.astype(np.float32)

    result = fmedical.apply_he_stain_augmentation(
        img=img,
        stain_matrix=stain_matrix,
        scale_factors=scale_factors,
        shift_values=shift_values,
        augment_background=True,
    )

    # Calculate changes in optical density
    def to_od(x):
        return -np.log((x.astype(np.float32) + 1) / 256)

    od_orig = to_od(img)
    od_result = to_od(result)

    # Exclude background pixels (where OD is very low)
    tissue_mask = np.any(od_orig > 0.15, axis=2)

    h_region_mask = tissue_mask[:50, 20:]
    e_region_mask = tissue_mask[50:, 20:]

    h_change = np.mean(od_result[:50, 20:][h_region_mask]) - np.mean(od_orig[:50, 20:][h_region_mask])
    e_change = np.mean(od_result[50:, 20:][e_region_mask]) - np.mean(od_orig[50:, 20:][e_region_mask])

    # Check direction of changes
    if expected_changes["h_change"] == "increase":
        assert h_change > 0, "H stain should increase"
    elif expected_changes["h_change"] == "decrease":
        assert h_change < 0, "H stain should decrease"
    else:  # stable
        np.testing.assert_allclose(h_change, 0, atol=0.15)

    if expected_changes["e_change"] == "increase":
        assert e_change > 0, "E stain should increase"
    elif expected_changes["e_change"] == "decrease":
        assert e_change < 0, "E stain should decrease"
    else:  # stable
        np.testing.assert_allclose(e_change, 0, atol=0.15)


def test_background_augmentation(synthetic_he_image):
    """Test that background augmentation flag works correctly."""
    img, stain_matrix, _ = synthetic_he_image

    result = fmedical.apply_he_stain_augmentation(
        img=img,
        stain_matrix=stain_matrix,
        scale_factors=np.array([2.0, 2.0]),
        shift_values=np.array([0.1, 0.1]),
        augment_background=False,
    )

    # Background region should be unchanged
    np.testing.assert_allclose(
        result[:20, :20],
        img[:20, :20],
        rtol=1e-5,
        atol=1,
    )


@pytest.mark.parametrize(
    "sat_shift, description",
    [
        (50, "small saturation increase"),
        (100, "medium saturation increase"),
        (200, "large saturation increase"),
        (255, "maximum saturation increase"),
    ],
)
def test_white_pixels_remain_white_with_saturation_increase(sat_shift, description):
    """Test that white pixels remain white when saturation is increased.

    This test verifies that increasing saturation doesn't affect white pixels,
    which should remain white regardless of saturation changes.
    """
    white_image = np.ones((10, 10, 3), dtype=np.uint8) * 255

    result = fpixel.shift_hsv(white_image, hue_shift=0, sat_shift=sat_shift, val_shift=0)

    # Check that all pixels are still white (255, 255, 255)
    np.testing.assert_array_equal(result, 255, err_msg=f"White pixels changed color with {description}")


@pytest.mark.parametrize(
    "image_type, sat_shift",
    [
        ("white_and_gray", 100),
        ("white_and_color", 100),
        ("white_black_color", 200),
    ],
)
def test_white_pixels_in_mixed_images(image_type, sat_shift):
    """Test that white pixels in mixed images remain white when saturation is increased."""
    if image_type == "white_and_gray":
        # White and gray image
        image = np.ones((10, 10, 3), dtype=np.uint8) * 255
        image[5:, 5:] = 128  # Gray area
    elif image_type == "white_and_color":
        # White and colored image
        image = np.ones((10, 10, 3), dtype=np.uint8) * 255
        image[5:, 5:] = [255, 0, 0]  # Red area
    else:  # white_black_color
        # White, black and colored image
        image = np.ones((12, 12, 3), dtype=np.uint8) * 255
        image[4:8, 4:8] = 0  # Black area
        image[8:, 8:] = [0, 255, 0]  # Green area

    # Store original white pixels for comparison
    white_mask = np.all(image == 255, axis=2)

    result = fpixel.shift_hsv(image, hue_shift=0, sat_shift=sat_shift, val_shift=0)

    # Check that white pixels remain white (vectorized)
    white_pixels = result[white_mask]
    np.testing.assert_array_equal(
        white_pixels,
        np.broadcast_to([255, 255, 255], white_pixels.shape),
        err_msg=f"White pixels changed color in {image_type} image",
    )

    # Non-white pixels should be affected by saturation (except black which has V=0)
    if image_type in {"white_and_color", "white_black_color"}:
        colored_mask = ~white_mask & ~np.all(image == 0, axis=2)  # Not white and not black

        # Convert original and result to HSV to check saturation directly
        original_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        result_hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)

        # Check that saturation was properly applied (vectorized)
        orig_sat = original_hsv[colored_mask, 1]
        actual_sat = result_hsv[colored_mask, 1]

        # Check that saturation increased or reached maximum
        assert np.all((actual_sat > orig_sat) | (actual_sat == 255)), (
            f"Saturation did not increase for some colored pixels in {image_type} image"
        )


def test_grayscale_image_with_saturation():
    """Test that grayscale images are handled correctly with saturation changes."""
    gray_image = np.ones((10, 10, 1), dtype=np.uint8) * 128

    # Apply saturation increase (should be ignored for grayscale)
    result = fpixel.shift_hsv(gray_image, hue_shift=0, sat_shift=100, val_shift=0)

    # Result should be the same as input for grayscale
    assert result.shape == gray_image.shape, "Output shape changed for grayscale image"
    np.testing.assert_array_equal(result, gray_image, err_msg="Grayscale values changed with saturation increase")


@pytest.mark.parametrize(
    "gray_value, sat_shift",
    [
        (128, 100),  # Medium gray
        (50, 200),  # Dark gray
        (200, 150),  # Light gray
    ],
)
def test_gray_pixels_remain_gray_with_saturation_increase(gray_value, sat_shift):
    """Test that gray pixels remain gray when saturation is increased.

    This test verifies that increasing saturation doesn't affect gray pixels,
    which should remain gray regardless of saturation changes.
    """
    gray_image = np.ones((10, 10, 3), dtype=np.uint8) * gray_value

    result = fpixel.shift_hsv(gray_image, hue_shift=0, sat_shift=sat_shift, val_shift=0)

    # Check that all pixels are still the same gray value
    expected = np.ones((10, 10, 3), dtype=np.uint8) * gray_value
    np.testing.assert_array_equal(
        result,
        expected,
        f"Gray pixels (value {gray_value}) changed color with saturation shift {sat_shift}",
    )


@pytest.mark.parametrize(
    "image_type, sat_shift",
    [
        ("gray_and_color", 100),
        ("multi_gray_and_color", 200),
    ],
)
def test_gray_pixels_in_mixed_images(image_type, sat_shift):
    """Test that gray pixels in mixed images remain gray when saturation is increased."""
    if image_type == "gray_and_color":
        # Gray and colored image
        image = np.ones((10, 10, 3), dtype=np.uint8) * 128  # Medium gray
        image[5:, 5:] = [200, 100, 50]  # Brown/orange color
    else:  # multi_gray_and_color
        # Multiple gray values and colored pixels
        image = np.ones((12, 12, 3), dtype=np.uint8) * 200  # Light gray
        image[4:8, 4:8] = 50  # Dark gray
        image[8:, 8:] = [100, 180, 220]  # Light blue

    # Store original gray pixels for comparison (all pixels where R=G=B)
    gray_mask = (image[:, :, 0] == image[:, :, 1]) & (image[:, :, 1] == image[:, :, 2])

    # Store original values for comparison
    original_values = image.copy()

    result = fpixel.shift_hsv(image, hue_shift=0, sat_shift=sat_shift, val_shift=0)

    # Check that gray pixels remain unchanged (vectorized)
    gray_pixels_result = result[gray_mask]
    gray_pixels_original = original_values[gray_mask]
    np.testing.assert_array_equal(gray_pixels_result, gray_pixels_original, err_msg="Gray pixels changed color")

    # Non-gray pixels should be affected by saturation
    colored_mask = ~gray_mask

    # Convert original and result to HSV to check saturation directly
    original_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    result_hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)

    # Check that saturation was properly applied to colored pixels (vectorized)
    orig_sat = original_hsv[colored_mask, 1]
    actual_sat = result_hsv[colored_mask, 1]

    # Check that saturation increased or reached maximum
    assert np.all((actual_sat > orig_sat) | (actual_sat == 255)), (
        f"Saturation did not increase for some colored pixels in {image_type} image"
    )


@pytest.mark.parametrize(
    ["shape", "dtype", "method", "num_output_channels"],
    [
        # Test grayscale output (num_output_channels=1)
        ((100, 100, 3), np.uint8, "weighted_average", 1),
        ((100, 100, 3), np.float32, "weighted_average", 1),
        ((50, 75, 3), np.uint8, "from_lab", 1),
        ((50, 75, 3), np.float32, "from_lab", 1),
        ((80, 60, 3), np.uint8, "desaturation", 1),
        ((80, 60, 3), np.float32, "desaturation", 1),
        ((70, 90, 3), np.uint8, "average", 1),
        ((70, 90, 3), np.float32, "average", 1),
        ((65, 85, 3), np.uint8, "max", 1),
        ((65, 85, 3), np.float32, "max", 1),
        ((100, 100, 3), np.uint8, "pca", 1),
        ((100, 100, 3), np.float32, "pca", 1),
        # Test multi-channel output
        ((100, 100, 3), np.uint8, "weighted_average", 3),
        ((100, 100, 3), np.float32, "weighted_average", 3),
        ((50, 75, 3), np.uint8, "from_lab", 2),
        ((50, 75, 3), np.float32, "from_lab", 2),
        ((80, 60, 3), np.uint8, "desaturation", 4),
        ((80, 60, 3), np.float32, "desaturation", 4),
        ((70, 90, 3), np.uint8, "average", 3),
        ((70, 90, 3), np.float32, "average", 3),
        ((65, 85, 3), np.uint8, "max", 5),
        ((65, 85, 3), np.float32, "max", 5),
        ((100, 100, 3), np.uint8, "pca", 3),
        ((100, 100, 3), np.float32, "pca", 3),
        # Test different input channel counts
        ((100, 100, 4), np.uint8, "average", 1),
        ((100, 100, 5), np.uint8, "max", 3),
        ((100, 100, 4), np.float32, "desaturation", 2),
        ((100, 100, 5), np.float32, "pca", 4),
    ],
)
def test_to_gray_preserves_original_image(shape, dtype, method, num_output_channels):
    """Test that to_gray doesn't modify the original image."""
    if dtype == np.uint8:
        original_img = np.random.randint(0, 256, shape, dtype=dtype)
    else:
        original_img = np.random.random(shape).astype(dtype)

    # Make a copy for comparison
    img_copy = original_img.copy()

    result = fpixel.to_gray(original_img, num_output_channels, method)

    # Check that original image is unchanged
    np.testing.assert_array_equal(
        original_img,
        img_copy,
        err_msg=f"to_gray modified the original image with method={method}",
    )

    expected_shape = (*shape[:-1], num_output_channels)

    assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape} for method={method}"

    # Check that result has same dtype as input
    assert result.dtype == dtype, f"Expected dtype {dtype}, got {result.dtype}"


@pytest.mark.parametrize(
    "input_shape,num_output_channels,expected_shape",
    [
        ((100, 100, 1), 1, (100, 100, 1)),
        ((100, 100, 1), 3, (100, 100, 3)),
        ((50, 75, 1), 4, (50, 75, 4)),
        ((80, 60, 1), 2, (80, 60, 2)),
        ((10, 10, 1), 10, (10, 10, 10)),
        ((1, 10, 1), 3, (1, 10, 3)),
        ((10, 1, 1), 5, (10, 1, 5)),
        ((1, 10, 10, 1), 4, (1, 10, 10, 4)),
        ((2, 5, 1, 1), 2, (2, 5, 1, 2)),
        ((1, 2, 5, 1, 1), 3, (1, 2, 5, 1, 3)),
    ],
)
def test_grayscale_to_multichannel_output_channels(input_shape, num_output_channels, expected_shape):
    """Test that grayscale_to_multichannel returns correct number of channels."""
    grayscale_img = np.random.random(input_shape).astype(np.float32)

    result = fpixel.grayscale_to_multichannel(grayscale_img, num_output_channels)

    assert result.shape == expected_shape, f"Expected shape {expected_shape}, got {result.shape}"

    # Check that all channels have the same values (replicated from grayscale)
    if num_output_channels > 1 and len(result.shape) > 2:
        for i in range(1, num_output_channels):
            np.testing.assert_array_equal(
                result[..., 0],
                result[..., i],
                err_msg=f"Channel {i} doesn't match channel 0",
            )


@pytest.mark.parametrize(
    "method",
    [
        "weighted_average",
        "from_lab",
        "desaturation",
        "average",
        "max",
        "pca",
    ],
)
def test_to_gray_all_methods_consistency(method):
    """Test that all to_gray methods produce valid grayscale images."""
    rgb_img_uint8 = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
    rgb_img_float32 = rgb_img_uint8.astype(np.float32) / 255.0

    # Test with single output channel
    gray_uint8 = fpixel.to_gray(rgb_img_uint8, 1, method)
    gray_float32 = fpixel.to_gray(rgb_img_float32, 1, method)

    assert gray_uint8.shape == (50, 50, 1), f"Incorrect shape for uint8 with method={method}"
    assert gray_float32.shape == (50, 50, 1), f"Incorrect shape for float32 with method={method}"

    assert gray_uint8.dtype == np.uint8, f"Incorrect dtype for uint8 with method={method}"
    assert gray_float32.dtype == np.float32, f"Incorrect dtype for float32 with method={method}"

    # Check value ranges
    assert gray_uint8.min() >= 0 and gray_uint8.max() <= 255, f"uint8 values out of range for method={method}"
    assert gray_float32.min() >= 0 and gray_float32.max() <= 1.0, f"float32 values out of range for method={method}"

    # Test with multiple output channels
    gray_multi_uint8 = fpixel.to_gray(rgb_img_uint8, 3, method)
    gray_multi_float32 = fpixel.to_gray(rgb_img_float32, 3, method)

    # Check shapes for multi-channel output
    assert gray_multi_uint8.shape == (50, 50, 3), f"Incorrect multi-channel shape for uint8 with method={method}"
    assert gray_multi_float32.shape == (50, 50, 3), f"Incorrect multi-channel shape for float32 with method={method}"

    for i in range(1, 3):
        np.testing.assert_array_equal(
            gray_multi_uint8[..., 0],
            gray_multi_uint8[..., i],
            err_msg=f"Channels not identical for uint8 with method={method}",
        )
        np.testing.assert_array_equal(
            gray_multi_float32[..., 0],
            gray_multi_float32[..., i],
            err_msg=f"Channels not identical for float32 with method={method}",
        )


@pytest.mark.parametrize("num_channels", [1, 2, 3, 4, 5])
def test_grayscale_to_multichannel_preserves_values(num_channels):
    gray = np.array([[0, 128, 255], [64, 192, 32]], dtype=np.uint8)[..., np.newaxis]

    result = fpixel.grayscale_to_multichannel(gray, num_channels)

    assert result.shape == (2, 3, num_channels)
    np.testing.assert_array_equal(result, np.broadcast_to(gray, result.shape))
    if num_channels == 1:
        assert result is gray


def test_grayscale_to_multichannel_float_values():
    """Test grayscale_to_multichannel with float values."""
    gray_float = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.1]], dtype=np.float32)[..., np.newaxis]

    # Test with 3 channels
    result = fpixel.grayscale_to_multichannel(gray_float, 3)

    assert result.shape == (2, 3, 3)
    assert result.dtype == np.float32

    # Check all channels have same values
    for i in range(3):
        np.testing.assert_array_almost_equal(result[..., i], gray_float[..., 0])


@pytest.mark.parametrize(
    "method",
    [
        "weighted_average",
        "from_lab",
        "desaturation",
        "average",
        "max",
        "pca",
    ],
)
def test_to_gray_methods(method):
    test_img = np.zeros((10, 10, 3), dtype=np.uint8)
    test_img[..., 0] = 255
    test_img[..., 1] = 128
    test_img[..., 2] = 0

    result = fpixel.to_gray(test_img, 1, method)

    if method == "weighted_average":
        expected = int(0.299 * 255 + 0.587 * 128 + 0.114 * 0)
        assert np.abs(result[0, 0, 0] - expected) <= 1, f"weighted_average result {result[0, 0, 0]} != {expected}"

    elif method == "average":
        expected = int((255 + 128 + 0) / 3)
        assert np.abs(result[0, 0, 0] - expected) <= 1, f"average result {result[0, 0, 0]} != {expected}"

    elif method == "max":
        assert result[0, 0, 0] == 255, f"max result {result[0, 0, 0]} != 255"

    elif method == "desaturation":
        expected = int((255 + 0) / 2)
        assert np.abs(result[0, 0, 0] - expected) <= 1, f"desaturation result {result[0, 0, 0]} != {expected}"

    assert result.min() >= 0 and result.max() <= 255, f"Result out of range for method={method}"


class TestSolarizeLutVectorized:
    """Verify vectorized np.where LUT matches reference list comprehension."""

    @pytest.mark.parametrize("threshold", [0.0, 0.3, 0.5, 0.7, 1.0])
    def test_lut_matches_reference(self, threshold):
        max_val = np.uint8(255)
        thresh_val = threshold * max_val

        ref_lut = np.array(
            [max_val - i if i >= thresh_val else i for i in range(256)],
            dtype=np.uint8,
        )

        indices = np.arange(256, dtype=np.uint8)
        vec_lut = np.where(indices >= thresh_val, max_val - indices, indices).astype(np.uint8)

        np.testing.assert_array_equal(vec_lut, ref_lut)

    @pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
    def test_solarize_output(self, threshold):
        rng = np.random.default_rng(137)
        img = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        result = fpixel.solarize(img, threshold)
        assert result.shape == img.shape
        assert result.dtype == np.uint8


class TestPosterizeBitwise:
    @pytest.mark.parametrize("bits", [1, 3, 4, 7])
    def test_scalar_bits_uint8(self, bits):
        rng = np.random.default_rng(137)
        img = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        mask = ~np.uint8(2 ** (8 - bits) - 1)

        result = fpixel.posterize(img, bits)

        np.testing.assert_array_equal(result, img & mask)

    def test_scalar_bits_float32(self):
        rng = np.random.default_rng(137)
        img_uint8 = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        img_float32 = convert_dtype(img_uint8, np.float32)
        mask = ~np.uint8(2 ** (8 - 4) - 1)

        result = fpixel.posterize(img_float32, 4)

        np.testing.assert_allclose(result, convert_dtype(img_uint8 & mask, np.float32), atol=1 / 255)

    def test_per_channel_bits_uint8(self):
        rng = np.random.default_rng(137)
        img = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        bits = [3, 4, 5]
        masks = np.array([~np.uint8(2 ** (8 - channel_bits) - 1) for channel_bits in bits], dtype=np.uint8)

        result = fpixel.posterize(img, bits)

        np.testing.assert_array_equal(result, img & masks)

    def test_per_channel_bits_batch_uint8(self):
        rng = np.random.default_rng(137)
        images = rng.integers(0, 256, (2, 16, 16, 3), dtype=np.uint8)
        bits = [3, 4, 5]
        expected = np.empty_like(images)
        for channel_idx, channel_bits in enumerate(bits):
            mask = ~np.uint8(2 ** (8 - channel_bits) - 1)
            np.bitwise_and(images[..., channel_idx], mask, out=expected[..., channel_idx])

        result = fpixel.posterize(images, bits)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("view", ["crop", "flipped"])
    def test_per_channel_bits_strided_input_uint8(self, view):
        rng = np.random.default_rng(137)
        base = rng.integers(0, 256, (24, 30, 5), dtype=np.uint8)
        img = base[3:19, 4:25] if view == "crop" else base[:, ::-1]
        original = img.copy()
        bits = [1, 3, 4, 6, 7]
        masks = np.array([~np.uint8(2 ** (8 - channel_bits) - 1) for channel_bits in bits], dtype=np.uint8)

        result = fpixel.posterize(img, bits)

        np.testing.assert_array_equal(result, original & masks)
        np.testing.assert_array_equal(img, original)


class TestToGrayDesaturationUint8FastPath:
    """Verify uint16 bit-shift fast path matches float32 reference."""

    @pytest.mark.parametrize("channels", [3, 4, 5])
    def test_uint8_matches_float_reference(self, channels):
        rng = np.random.default_rng(137)
        img = rng.integers(0, 256, (50, 50, channels), dtype=np.uint8)

        float_ref = (
            np.max(img.astype(np.float32), axis=-1, keepdims=True)
            + np.min(img.astype(np.float32), axis=-1, keepdims=True)
        ) / 2
        float_ref = float_ref.astype(np.uint8)

        result = fpixel.to_gray_desaturation(img)
        np.testing.assert_array_equal(result, float_ref)

    def test_edge_values(self):
        img = np.array([[[0, 255, 128]]], dtype=np.uint8)
        result = fpixel.to_gray_desaturation(img)
        expected = (255 + 0) // 2
        assert result[0, 0, 0] == expected

    @pytest.mark.parametrize("shape", [(2, 16, 16, 3), (2, 4, 16, 16, 3)])
    def test_uint8_batch_and_volume_match_reference(self, shape):
        rng = np.random.default_rng(137)
        img = rng.integers(0, 256, shape, dtype=np.uint8)

        ch_max = np.max(img, axis=-1, keepdims=True).astype(np.uint16)
        ch_min = np.min(img, axis=-1, keepdims=True).astype(np.uint16)
        expected = ((ch_max + ch_min) >> 1).astype(np.uint8)

        result = fpixel.to_gray_desaturation(img)
        np.testing.assert_array_equal(result, expected)


class TestToGrayDesaturationNonUint8:
    """Verify non-uint8 desaturation paths remain correct."""

    def test_float32_matches_formula(self):
        rng = np.random.default_rng(137)
        img = rng.random((32, 32, 3)).astype(np.float32)
        result = fpixel.to_gray_desaturation(img)
        ref = (np.max(img, axis=-1, keepdims=True) + np.min(img, axis=-1, keepdims=True)) * 0.5
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, ref, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("channels", [3, 5])
    def test_float32_multichannel(self, channels):
        rng = np.random.default_rng(137)
        img = rng.random((32, 32, channels)).astype(np.float32)
        result = fpixel.to_gray_desaturation(img)
        ref = (np.max(img, axis=-1, keepdims=True) + np.min(img, axis=-1, keepdims=True)) * 0.5
        np.testing.assert_allclose(result, ref, rtol=1e-6, atol=1e-6)


class TestSharpenGaussianFused:
    """Verify add_weighted fusion matches explicit unsharp mask formula."""

    def test_matches_explicit_formula(self):
        rng = np.random.default_rng(137)
        img = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8).astype(np.float32) / 255.0
        alpha = 0.5
        sigma = 1.5
        kernel_size = 0
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

        ref = np.clip(img + alpha * (img - blurred), 0, 1)
        result = fpixel.sharpen_gaussian(img.copy(), alpha=alpha, kernel_size=kernel_size, sigma=sigma)

        np.testing.assert_allclose(result, ref, atol=1e-5)


class TestEqualizePilHistogramFilter:
    """Verify boolean indexing matches list comprehension filter."""

    def test_histogram_filter_equivalence(self):
        histogram = np.array([0, 10, 0, 5, 0, 20, 3, 0], dtype=np.float32)

        ref = np.array([_f for _f in histogram if _f])
        vec = histogram[histogram > 0]

        np.testing.assert_array_equal(vec, ref)


@pytest.mark.parametrize("factor", [-0.5, -0.001, 0.001, 0.5])
@pytest.mark.parametrize("shape", [(1, 1, 3), (31, 74, 3)])
def test_adjust_hue_uint8_matches_strided_hsv_reference(factor, shape):
    image = np.random.default_rng(137).integers(0, 256, shape, dtype=np.uint8)[:, ::-1]
    before = image.copy()
    image.setflags(write=False)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lut = np.mod(np.arange(256, dtype=np.int16) + 180 * factor, 180).astype(np.uint8)
    hsv[..., 0] = lut[hsv[..., 0]]
    expected = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    result = fpixel.adjust_hue_torchvision(image, factor)

    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(image, before, strict=True)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_adjust_saturation_grayscale_channel_is_identity(dtype):
    rng = np.random.default_rng(137)
    image = (
        rng.integers(0, 256, (17, 13, 1), dtype=np.uint8)
        if dtype is np.uint8
        else rng.random((17, 13, 1), dtype=np.float32).astype(dtype)
    )
    original = image.copy()

    result = fpixel.adjust_saturation_torchvision(image, factor=0.5)

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(image, original)


def test_adjust_saturation_rejects_the_removed_gamma_argument():
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        fpixel.adjust_saturation_torchvision(image, factor=0.5, gamma=0)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("factor", [0, 0.5])
@pytest.mark.parametrize("shape", [(2, 5, 1, 5), (2, 3, 5, 1, 5)])
def test_saturation_keeps_singleton_width_after_channel_reduction(dtype, factor, shape):
    source = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    if dtype != np.uint8:
        source = source.astype(dtype) / 137
    source.flags.writeable = False
    original = source.copy()
    frames = source.reshape(-1, *shape[-3:])
    expected = np.stack([fpixel.adjust_saturation_torchvision(frame, factor) for frame in frames]).reshape(shape)

    result = fpixel.adjust_saturation_torchvision(source, factor)

    assert result.shape == source.shape
    assert result.dtype == source.dtype
    np.testing.assert_allclose(result, expected, rtol=0, atol=1 if dtype == np.uint8 else 1e-7)
    np.testing.assert_array_equal(source, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("shape", [(1, 7, 3), (5, 1, 3), (1, 5, 1, 3)])
@pytest.mark.parametrize(
    "operation",
    [
        fpixel.to_gray_weighted_average,
        fpixel.to_gray_from_lab,
        fpixel.to_gray_desaturation,
        fpixel.to_gray_average,
        fpixel.to_gray_max,
        fpixel.to_gray_pca,
    ],
)
def test_grayscale_producers_preserve_explicit_channel(operation, shape, dtype):
    source = np.random.default_rng(137).integers(0, 256, shape, dtype=np.uint8)
    if dtype != np.uint8:
        source = source.astype(dtype) / 255
    source.flags.writeable = False
    original = source.copy()

    result = operation(source)

    assert result.shape == (*source.shape[:-1], 1)
    assert result.dtype == source.dtype
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(source, original)


def _reference_apply_halftone(img, dot_size, blend):
    """The per-dot conversion implementation with one stencil per cell, kept as an independent oracle."""
    img, input_dtype = fillumination.to_uint8_working_image(img)
    img = np.ascontiguousarray(img)
    height, width = img.shape[:2]
    num_channels = img.shape[-1]
    luminance = (
        np.asarray(fillumination.mean(img, axis=-1)).astype(np.float32) / 255
        if num_channels > 1
        else img[..., 0].astype(np.float32) / 255
    )
    y_starts = np.arange(0, height, dot_size)
    x_starts = np.arange(0, width, dot_size)
    y_ends = np.minimum(y_starts + dot_size, height)
    x_ends = np.minimum(x_starts + dot_size, width)
    cell_counts = (y_ends - y_starts)[:, None] * (x_ends - x_starts)[None, :]
    cell_colors = np.add.reduceat(np.add.reduceat(img.astype(np.uint32), y_starts, axis=0), x_starts, axis=1)
    cell_colors //= cell_counts[..., None].astype(np.uint32)
    cell_lum = np.add.reduceat(np.add.reduceat(luminance.astype(np.float64), y_starts, axis=0), x_starts, axis=1)
    cell_radii = np.maximum(1, (dot_size * 0.5 * (cell_lum / cell_counts)).astype(np.int64))
    canvas = np.zeros_like(img)
    for row, (y_start, y_end) in enumerate(zip(y_starts.tolist(), y_ends.tolist(), strict=True)):
        for col, (x_start, x_end) in enumerate(zip(x_starts.tolist(), x_ends.tolist(), strict=True)):
            radius = int(cell_radii[row, col])
            color = cell_colors[row, col]
            if num_channels > 4:
                dot_mask = np.zeros((y_end - y_start, x_end - x_start), dtype=np.uint8)
                cv2.circle(
                    dot_mask, ((x_end - x_start) // 2, (y_end - y_start) // 2), radius, 255, -1, lineType=cv2.LINE_AA
                )
                canvas[y_start:y_end, x_start:x_end][dot_mask > 0] = color.astype(img.dtype)
            else:
                cv2.circle(
                    canvas,
                    ((x_start + x_end) // 2, (y_start + y_end) // 2),
                    radius,
                    tuple(color.tolist()) if num_channels > 1 else int(color[0]),
                    -1,
                    lineType=cv2.LINE_AA,
                )
    if blend > 0:
        return fillumination.restore_uint8_working_image(
            fillumination.add_weighted(img, blend, canvas, 1.0 - blend), input_dtype
        )
    return fillumination.restore_uint8_working_image(canvas, input_dtype)


@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5, 7])
@pytest.mark.parametrize("shape", [(64, 64), (97, 131), (33, 50), (8, 300)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("dot_size", [2, 5, 8, 16, 40])
@pytest.mark.parametrize("blend", [0.0, 0.4])
def test_halftone_matches_the_per_dot_reference_bytes(channels, shape, dtype, dot_size, blend):
    base = np.random.default_rng(137).random((*shape, channels), dtype=np.float32)
    image = (base * 255).astype(np.uint8) if dtype == np.uint8 else base.astype(dtype)
    before = image.copy()

    result = fillumination.apply_halftone(image, dot_size, blend)

    expected = _reference_apply_halftone(image, dot_size, blend)
    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(image, before, strict=True)


def test_halftone_shares_one_stencil_per_distinct_cell_size_and_radius(monkeypatch):
    image = np.random.default_rng(1).integers(0, 256, (50, 70, 6), dtype=np.uint8)
    circles = []
    original = cv2.circle

    def recording(img, center, radius, *args, **kwargs):
        circles.append((img.shape, radius))
        return original(img, center, radius, *args, **kwargs)

    monkeypatch.setattr(cv2, "circle", recording)

    fillumination.apply_halftone(image, 10, 0.0)

    assert len(circles) == len(set(circles))
    assert len(circles) < 5 * 7


def _sun_flare_circles(height, width, count, seed):
    rng = np.random.default_rng(seed)
    return [
        (
            float(rng.uniform(0.05, 0.2)),
            (int(rng.integers(0, width)), int(rng.integers(0, height))),
            int(rng.integers(20, 3000)),
            tuple(int(v) for v in rng.integers(180, 256, 3)),
        )
        for _ in range(count)
    ]


def _sun_flare_batch(dtype, shape, seed):
    base = np.random.default_rng(seed).random(shape, dtype=np.float32)
    return (base * 255).astype(np.uint8) if dtype == np.uint8 else base.astype(dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("shape", [(1, 64, 64, 3), (4, 97, 131, 3), (3, 40, 200, 3), (5, 128, 128, 3)])
@pytest.mark.parametrize("src_radius", [10, 40, 150])
def test_sun_flare_physics_images_match_per_image_bytes(dtype, shape, src_radius):
    images = _sun_flare_batch(dtype, shape, seed=shape[1])
    before = images.copy()
    height, width = shape[1:3]
    center = (width // 3, height // 2)
    color = (255, 240, 200)
    circles = _sun_flare_circles(height, width, 6, seed=src_radius)

    result = fweather.add_sun_flare_physics_based_images(images, center, src_radius, color, circles)

    expected = np.stack(
        [fweather.add_sun_flare_physics_based(frame, center, src_radius, color, circles) for frame in images]
    )
    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )
    np.testing.assert_array_equal(images, before, strict=True)
    assert not np.shares_memory(result, images)


def test_sun_flare_physics_images_chunking_does_not_change_bytes(monkeypatch):
    images = _sun_flare_batch(np.uint8, (7, 50, 60, 3), seed=3)
    circles = _sun_flare_circles(50, 60, 4, seed=1)
    whole = fweather.add_sun_flare_physics_based_images(images, (20, 25), 30, (255, 255, 200), circles)

    monkeypatch.setattr(fweather, "_SUN_FLARE_CHUNK_ELEMENTS", 1)
    chunked = fweather.add_sun_flare_physics_based_images(images, (20, 25), 30, (255, 255, 200), circles)

    np.testing.assert_array_equal(chunked, whole, strict=True)


def test_sun_flare_physics_images_render_the_flare_layer_once(monkeypatch):
    images = _sun_flare_batch(np.uint8, (6, 40, 40, 3), seed=4)
    calls = []
    original = fweather.render_sun_flare_physics_layer

    def spy(*args, **kwargs):
        calls.append(args[:2])
        return original(*args, **kwargs)

    monkeypatch.setattr(fweather, "render_sun_flare_physics_layer", spy)

    fweather.add_sun_flare_physics_based_images(images, (10, 10), 20, (255, 255, 255), [])

    assert calls == [(40, 40)]


@pytest.mark.parametrize("method", ["overlay", "physics_based"])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_sun_flare_batch_matches_per_image_functional(method, dtype, seed, monkeypatch):
    images = _sun_flare_batch(dtype, (5, 96, 120, 3), seed=seed)
    transform = A.RandomSunFlare(method=method, p=1)
    sampled = []
    batch_name = "add_sun_flare_physics_based_images" if method == "physics_based" else "add_sun_flare_overlay"
    original = getattr(fpixel, batch_name)

    def record(images, center, src_radius, src_color, circles):
        sampled.append((center, src_radius, src_color, circles))
        return original(images, center, src_radius, src_color, circles)

    monkeypatch.setattr(fpixel, batch_name, record)

    result = A.Compose([transform], seed=seed)(images=images.copy())["images"]

    center, src_radius, src_color, circles = sampled[0]
    per_image = fpixel.add_sun_flare_physics_based if method == "physics_based" else fpixel.add_sun_flare_overlay
    expected = np.stack([per_image(frame, center, src_radius, src_color, circles) for frame in images])
    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )


@pytest.mark.parametrize("method", ["overlay", "physics_based"])
def test_random_sun_flare_batch_unsupported_channels_returns_input(method):
    images = np.random.default_rng(0).integers(0, 256, (3, 32, 32, 1), dtype=np.uint8)

    result = A.RandomSunFlare(method=method, p=1).apply_to_images(images, flare_center=(5, 5), circles=[])

    assert result is images


def test_uint8_desaturation_midpoint_is_exact_for_every_channel_pair() -> None:
    values = np.arange(256, dtype=np.uint8)
    first, second = np.meshgrid(values, values)
    volume = np.stack([first, second], axis=-1)[None]

    result = fcolor.to_gray_desaturation(volume)

    expected = ((first.astype(np.uint16) + second) >> 1).astype(np.uint8)[None, ..., None]
    np.testing.assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize("channels", [3, 4, 7])
def test_batch_desaturation_matches_the_widened_midpoint(channels: int) -> None:
    batch = np.random.default_rng(channels).integers(0, 256, (3, 17, 19, channels), dtype=np.uint8)
    before = batch.copy()

    result = fcolor.to_gray_desaturation(batch)

    wide = batch.max(axis=-1, keepdims=True).astype(np.uint16) + batch.min(axis=-1, keepdims=True)
    np.testing.assert_array_equal(result, (wide >> 1).astype(np.uint8), strict=True)
    np.testing.assert_array_equal(batch, before, strict=True)


@pytest.mark.parametrize("layout", ["C", "F", "strided"])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_volume_channel_shuffle_matches_copy_then_index_with_the_same_layout(layout: str, dtype) -> None:
    rng = np.random.default_rng(7)
    base = rng.random((5, 9, 11, 5), dtype=np.float32)
    volume = (base * 255).astype(np.uint8) if dtype == np.uint8 else base.astype(dtype)
    if layout == "F":
        volume = np.asfortranarray(volume)
    elif layout == "strided":
        volume = np.concatenate([volume, volume], axis=2)[:, :, ::2]
    order = [3, 0, 4, 1, 2]
    before = volume.copy()

    result = fcolor.volume_channel_shuffle(volume, order)

    expected = volume.copy()[..., order]
    np.testing.assert_array_equal(result, expected, strict=True)
    assert result.strides == expected.strides
    assert not np.shares_memory(result, volume)
    np.testing.assert_array_equal(volume, before, strict=True)


def _snow_bleach_reference(img: np.ndarray, snow_point: float, brightness_coeff: float) -> np.ndarray:
    """Per-pixel bleach through a float32 lightness plane, as `add_snow_bleach` did before the lookup table."""
    input_dtype = img.dtype
    if input_dtype == np.float16:
        img = convert_dtype(img, np.float32)
    max_value = MAX_VALUES_BY_DTYPE[np.dtype(img.dtype)]
    threshold = (snow_point * max_value / 2) + (max_value / 3)
    hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    lightness = hls[:, :, 1].astype(np.float32)
    lightness[lightness < threshold] *= brightness_coeff
    hls[:, :, 1] = clip(lightness, img.dtype)
    result = cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)
    return convert_dtype(result, input_dtype) if input_dtype == np.float16 else result


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("snow_point", [0.0, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("brightness_coeff", [0.7, 1.0, 1.5, 2.5])
def test_add_snow_bleach_matches_the_per_pixel_reference_and_keeps_the_input(
    dtype: type, snow_point: float, brightness_coeff: float
) -> None:
    rng = np.random.default_rng(11)
    base = rng.random((37, 41, 3), dtype=np.float32)
    image = (base * 255).astype(np.uint8) if dtype == np.uint8 else base.astype(dtype)
    before = image.copy()

    result = fweather.add_snow_bleach(image, snow_point, brightness_coeff)

    np.testing.assert_array_equal(result, _snow_bleach_reference(image, snow_point, brightness_coeff), strict=True)
    np.testing.assert_array_equal(image, before, strict=True)
    assert not np.shares_memory(result, image)


def test_add_snow_bleach_uint8_covers_every_lightness_value() -> None:
    ramp = np.arange(256, dtype=np.uint8)
    image = np.stack([ramp, ramp, ramp], axis=-1)[None]

    result = fweather.add_snow_bleach(image, 0.5, 1.8)

    np.testing.assert_array_equal(result, _snow_bleach_reference(image, 0.5, 1.8), strict=True)


def test_ordered_dither_matches_the_digest_recorded_before_the_matrix_level_offset() -> None:
    from albumentations.augmentations.pixel.dithering_functional import ordered_dither, ordered_dither_uint8

    rng = np.random.default_rng(0)
    digest = hashlib.sha256()
    for shape in ((5, 7, 3), (33, 17, 1), (64, 64, 3), (40, 50, 5), (700, 900, 3)):
        for n_colors in (2, 3, 4, 16):
            for matrix_size in (2, 4, 8, 16):
                image = rng.integers(0, 256, shape, dtype=np.uint8)
                before = image.copy()
                digest.update(ordered_dither_uint8(image, n_colors, matrix_size).tobytes())
                np.testing.assert_array_equal(image, before, strict=True)
                digest.update(ordered_dither(rng.random(shape, dtype=np.float32), n_colors, matrix_size).tobytes())

    assert digest.hexdigest()[:12] == "379ef9d2972e"


def test_vignette_mask_matches_the_digest_recorded_before_the_in_place_form() -> None:
    digest = hashlib.sha256()
    for height, width in ((1, 1), (1, 7), (7, 1), (33, 41), (100, 100), (480, 640), (1000, 3)):
        for intensity in (0.0, 0.3, 0.5, 1.0):
            for center_x, center_y in ((0.5, 0.5), (0.0, 1.0), (0.3, 0.8), (1.0, 0.0)):
                mask = fillumination._create_vignette_mask(height, width, intensity, center_x, center_y)
                assert mask.dtype == np.float32
                assert mask.shape == (height, width)
                digest.update(mask.tobytes() + str(mask.dtype).encode() + str(mask.shape).encode())

    assert digest.hexdigest()[:12] == "da7193695590"


@pytest.mark.parametrize("center_type", [float, np.float32, np.float64])
def test_vignette_mask_is_float32_for_numpy_scalar_centers(center_type: type) -> None:
    mask = fillumination._create_vignette_mask(33, 41, 0.5, center_type(0.3), center_type(0.8))

    assert mask.dtype == np.float32
    assert mask.shape == (33, 41)


def _separable_convolve_via_input_copy(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Oracle: the previous implementation, which filtered in place inside a copy of the input."""
    input_dtype = img.dtype
    is_half = input_dtype.type is np.float16
    working = np.array(img, dtype=np.float32 if is_half else input_dtype.newbyteorder("="), copy=True, order="C")
    apply_cv2_filter(cv2.sepFilter2D, working, ddepth=-1, kernelX=kernel, kernelY=kernel, dst=working)
    result = np.clip(working, 0, 255 if input_dtype.type is np.uint8 else 1, out=working if not is_half else None)
    if is_half:
        result = result.astype(np.float16)
    if not input_dtype.isnative:
        result = result.astype(input_dtype)
    return result


def test_separable_convolve_matches_the_input_copy_oracle_and_leaves_input_untouched() -> None:
    rng = np.random.default_rng(0)
    gaussian = cv2.getGaussianKernel(5, 1.0).astype(np.float32).ravel()
    sharpen = np.array([-1, 0, 3, 0, -1], np.float32)
    for dtype in (np.uint8, np.float32, np.float16, ">f4"):
        for channels in (1, 3, 5, 9):
            if dtype is np.uint8:
                image = (rng.random((40, 50, channels)) * 255).astype(np.uint8)
            else:
                image = rng.random((40, 50, channels), dtype=np.float32).astype(dtype)
            for kernel in (gaussian, sharpen):
                for source in (image, image[:, ::2]):
                    before = source.copy()
                    result = fpixel.separable_convolve(source, kernel)
                    np.testing.assert_array_equal(source, before)
                    assert not np.shares_memory(result, source)
                    assert result.dtype == source.dtype
                    np.testing.assert_array_equal(result, _separable_convolve_via_input_copy(source, kernel))


def _exposure_multiply_oracle(images: np.ndarray, gains: np.ndarray) -> np.ndarray:
    flattened = images.reshape(gains.size, -1)
    return cv2.multiply(flattened, np.broadcast_to(gains.reshape(-1, 1), flattened.shape), dtype=cv2.CV_8U).reshape(
        images.shape
    )


@pytest.mark.parametrize(
    "shape",
    [
        (3, 40, 50, 3),
        (3, 100, 100, 3),
        (4, 128, 128, 1),
        (2, 3, 64, 64, 3),
        (1, 200, 200, 5),
        (2, 100, 100, 128),
        (2, 100, 100, 129),
    ],
)
@pytest.mark.parametrize("gain_dtype", [np.float32, np.float64])
def test_exposure_match_batch_uint8_lookup_matches_the_multiply_oracle(
    shape: tuple[int, ...], gain_dtype: type
) -> None:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, shape, dtype=np.uint8)
    gains = rng.uniform(0, 3, shape[:-3]).astype(gain_dtype)
    before = images.copy()

    result = fcolor.exposure_match_batch(images, gains)

    np.testing.assert_array_equal(result, _exposure_multiply_oracle(images, gains))
    np.testing.assert_array_equal(images, before)
    assert not np.shares_memory(result, images)


@pytest.mark.parametrize("gain_dtype", [np.float32, np.float64])
def test_exposure_match_batch_uint8_lookup_rounds_halfway_and_near_halfway_gains_like_multiply(
    gain_dtype: type,
) -> None:
    ramp = np.arange(256, dtype=np.uint8)
    images = np.tile(ramp, 118)[: 100 * 100 * 3].reshape(1, 100, 100, 3)
    images = np.repeat(images, 12, axis=0)
    gains = np.array(
        [0.5, 1.5, 2.5, 0.0, 1.0, 3.99, 0.25, 0.75, 0.50000002, 0.49999998, 1.0000001, 254 / 255],
        dtype=gain_dtype,
    )

    result = fcolor.exposure_match_batch(images, gains)

    np.testing.assert_array_equal(result, _exposure_multiply_oracle(images, gains))


def test_exposure_match_batch_uint8_lookup_accepts_fortran_and_strided_input() -> None:
    rng = np.random.default_rng(0)
    gains = np.array([0.7, 1.3], dtype=np.float32)
    base = rng.integers(0, 256, (2, 100, 100, 6), dtype=np.uint8)
    for images in (np.asfortranarray(base[..., :3]), base[..., ::2]):
        result = fcolor.exposure_match_batch(images, gains)
        np.testing.assert_array_equal(result, _exposure_multiply_oracle(np.ascontiguousarray(images), gains))


@pytest.mark.parametrize("channels", [1, 3, 5, 128, 129])
@pytest.mark.parametrize("ensure_safe_output", [False, True])
def test_brightness_contrast_batch_uint8_applies_one_table_per_image(channels: int, ensure_safe_output: bool) -> None:
    rng = np.random.default_rng(0)
    ramp = np.arange(256, dtype=np.uint8)
    images = rng.integers(0, 256, (3, 64, 64, channels), dtype=np.uint8)
    flat = images.reshape(3, -1)
    flat[:, :256] = ramp  # every input value occurs, so the table can be read back from the output
    before = images.copy()

    result = ftorchvision.apply_brightness_contrast_torchvision_batch(
        images, 1.3, 0.7, ensure_safe_output=ensure_safe_output
    )

    assert result.dtype == np.uint8
    assert result.shape == images.shape
    np.testing.assert_array_equal(images, before)
    assert not np.shares_memory(result, images)
    tables = result.reshape(3, -1)[:, :256]
    expected = np.take_along_axis(tables, images.reshape(3, -1), axis=1).reshape(images.shape)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float16])
@pytest.mark.parametrize("shape", [(0, 4, 8, 8, 3), (1, 3, 9, 7, 1), (3, 5, 16, 16, 3), (2, 4, 10, 10, 5)])
@pytest.mark.parametrize("gain_range", [None, (0.5, 2.0)])
def test_volume_collection_exposure_gains_match_the_float64_sum_oracle(
    dtype: type, shape: tuple[int, ...], gain_range: tuple[float, float] | None
) -> None:
    rng = np.random.default_rng(0)
    if dtype is np.uint8:
        volumes = rng.integers(0, 256, shape, dtype=np.uint8)
    else:
        volumes = rng.random(shape, dtype=np.float32).astype(dtype)

    result = _volume_collection_exposure_gains(volumes, 0.45, gain_range)

    item_count, depth, height, width, channels = shape
    if item_count == 0:
        expected = np.ones(depth, dtype=np.float32)
    else:
        sums = np.sum(volumes, axis=(0, 2, 3, 4), dtype=np.float64)
        means = sums / (item_count * height * width * channels * MAX_VALUES_BY_DTYPE[volumes.dtype])
        expected = 0.45 / np.maximum(means, 1e-6)
        if gain_range is not None:
            expected = np.clip(expected, *gain_range)
        expected = expected.astype(np.float32)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)
