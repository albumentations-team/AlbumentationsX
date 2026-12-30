import cv2
import numpy as np
import pytest
from albucore import MAX_VALUES_BY_DTYPE
from skimage.measure import label as ski_label

import albumentations as A
import albumentations.augmentations.dropout.functional as fdropout
from albumentations.augmentations.dropout.functional import label as cv_label
from tests.utils import set_seed


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("fill", [0, -0.0, 137, 0.125, (0.5, 0, 0.25)])
@pytest.mark.parametrize("shape", [(4, 7, 19), (2, 3, 4, 7, 19), (4, 7, 128), (4, 7, 129), (0, 7, 19)])
def test_channel_dropout_fill_matches_index_assignment(
    dtype: type[np.generic],
    fill: tuple[float, ...] | float,
    shape: tuple[int, ...],
) -> None:
    image = np.random.default_rng(137).integers(1, 200, shape, dtype=np.uint8).astype(dtype)
    original = image.copy()
    selected_channels = (7, 1, -1)
    expected = image.copy()
    expected[..., selected_channels] = fill

    result = fdropout.channel_dropout(image, selected_channels, fill)

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)
    assert result.dtype == image.dtype
    assert result is not image
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(("shape", "batched"), [((0, 7, 3), False), ((2, 0, 7, 3), True)])
def test_channel_dropout_mean_accepts_empty_spatial_axes(shape: tuple[int, ...], batched: bool) -> None:
    image = np.empty(shape, dtype=np.uint8)

    result = fdropout.channel_dropout(image, (0,), "mean", batched=batched)

    np.testing.assert_array_equal(result, image)
    assert result.dtype == image.dtype


@pytest.mark.parametrize(
    "shape, dtype, connectivity",
    [
        ((8, 8), np.uint8, 1),
        ((10, 10), np.uint8, 2),
        ((12, 12), np.int32, 1),
        ((12, 12), np.int32, 2),
        ((14, 14), np.uint8, 1),
        ((35, 35), np.uint8, 2),
    ],
)
def test_label_function(shape, dtype, connectivity):
    set_seed(137)
    mask = np.random.randint(0, 2, shape).astype(dtype)

    # Compare results with scikit-image
    ski_result = ski_label(mask, connectivity=connectivity)
    cv_result = cv_label(mask, connectivity=connectivity)

    np.testing.assert_array_equal(cv_result, ski_result), "Label results do not match"


@pytest.mark.parametrize(
    "shape, dtype, connectivity",
    [
        ((10, 10), np.uint8, 1),
        ((20, 20), np.int32, 2),
        ((30, 30), np.uint8, 1),
    ],
)
def test_label_function_return_num(shape, dtype, connectivity):
    # Use independent RNG with unique seed for each test to avoid order-dependent results
    # Derive seed from shape and connectivity for reproducibility
    seed = 137 + shape[0] + connectivity
    rng = np.random.default_rng(seed)
    mask = rng.integers(0, 2, shape).astype(dtype)

    ski_result, ski_num = ski_label(mask, connectivity=connectivity, return_num=True)
    cv_result, cv_num = cv_label(mask, connectivity=connectivity, return_num=True)

    np.testing.assert_array_equal(cv_result, ski_result), "Label results do not match"
    assert ski_num == cv_num, "Number of labels do not match"


@pytest.mark.parametrize(
    "shape, num_objects",
    [
        ((10, 10), 3),
        ((20, 20), 5),
        ((30, 30), 10),
    ],
)
def test_label_function_with_multiple_objects(shape, num_objects):
    set_seed(43)
    mask = np.zeros(shape, dtype=np.uint8)
    for i in range(1, num_objects + 1):
        x, y = np.random.randint(0, shape[0]), np.random.randint(0, shape[1])
        mask[x : x + 3, y : y + 3] = i

    ski_result, ski_num = ski_label(mask, return_num=True)
    cv_result, cv_num = cv_label(mask, return_num=True)

    # Check for one-to-one mapping
    combined = np.stack((ski_result, cv_result))
    unique_combinations = np.unique(combined.reshape(2, -1).T, axis=0)

    assert len(unique_combinations) == len(np.unique(ski_result)) == len(np.unique(cv_result)), (
        "Labels are not equal up to enumeration"
    )

    assert ski_num == cv_num, "Number of labels do not match"
    assert cv_num == num_objects, f"Expected {num_objects} labels, got {cv_num}"


def test_label_function_empty_mask():
    mask = np.zeros((10, 10), dtype=np.uint8)

    ski_result, ski_num = ski_label(mask, return_num=True)
    cv_result, cv_num = cv_label(mask, return_num=True)

    np.testing.assert_array_equal(cv_result, ski_result), "Label results do not match for empty mask"
    assert ski_num == cv_num == 0, "Number of labels should be 0 for empty mask"


def test_label_function_full_mask():
    mask = np.ones((10, 10), dtype=np.uint8)

    ski_result, ski_num = ski_label(mask, return_num=True)
    cv_result, cv_num = cv_label(mask, return_num=True)

    np.testing.assert_array_equal(cv_result, ski_result), "Label results do not match for full mask"
    assert ski_num == cv_num, "Number of labels should be 2 for full mask (background + one object)"


@pytest.mark.parametrize(
    "img, fill",
    [
        # Single-channel image, fill is a number
        (np.zeros((10, 10), dtype=np.uint8), 255),
        # Multi-channel image with different channel counts, fill is a number (applied to all channels)
        (np.zeros((10, 10, 3), dtype=np.uint8), 255),
        # Multi-channel image, fill is a tuple with different values for different channels
        (np.zeros((10, 10, 3), dtype=np.uint8), (128, 128, 128)),
        # Multi-channel image, fill is a list with different values
        (np.zeros((10, 10, 2), dtype=np.uint8), [64, 192]),
        # Multi-channel image, fill is a np.ndarray with different values
        (np.zeros((10, 10, 3), dtype=np.uint8), np.array([32, 64, 96], dtype=np.uint8)),
        (np.zeros((10, 10, 3), dtype=np.uint8), np.array([[32], [64], [96]], dtype=np.uint8)),
        (np.zeros((10, 10, 3), dtype=np.uint8), np.array([32, 64, 96]).T),
    ],
)
def test_cutout_with_various_fill_values(img, fill):
    holes = [(2, 2, 5, 5)]
    generator = np.random.default_rng(137)
    result = fdropout.cutout(img, holes, fill, generator)

    # Compute expected result
    expected_result = img.copy()
    for x1, y1, x2, y2 in holes:
        if isinstance(fill, (int, float)):
            fill_array = np.array(fill, dtype=img.dtype)
        else:
            fill_array = np.array(fill, dtype=img.dtype).reshape(-1)
        if img.ndim == 2:  # Single-channel image
            expected_result[y1:y2, x1:x2] = fill_array
        else:  # Multi-channel image
            fill_shape = (y2 - y1, x2 - x1, img.shape[2]) if img.ndim == 3 else (y2 - y1, x2 - x1)
            expected_fill = np.full(fill_shape, fill_array, dtype=img.dtype)
            expected_result[y1:y2, x1:x2] = expected_fill[: y2 - y1, : x2 - x1]

    # Check the filled values
    np.testing.assert_array_equal(result, expected_result, err_msg="The result does not match the expected output.")


@pytest.mark.parametrize(
    "img_shape, fill",
    [
        ((10, 10, 1), "random"),
        ((10, 10, 3), "random"),
        ((10, 10, 1), "random_uniform"),
        ((10, 10, 3), "random_uniform"),
    ],
)
def test_cutout_with_random_fills(img_shape, fill):
    img = np.zeros(img_shape, dtype=np.uint8)
    holes = np.array([[2, 2, 5, 5]])
    generator = np.random.default_rng(137)

    result = fdropout.cutout(img, holes, fill, generator)
    filled_pixels = result[2:5, 2:5].reshape(-1, img_shape[-1])
    assert np.any(filled_pixels != 0)
    if fill == "random_uniform":
        np.testing.assert_array_equal(filled_pixels, np.broadcast_to(filled_pixels[0], filled_pixels.shape))
    else:
        assert len(np.unique(filled_pixels, axis=0)) > 1
    outside_hole = np.ones(img_shape[:2], dtype=bool)
    outside_hole[2:5, 2:5] = False
    np.testing.assert_array_equal(result[outside_hole], 0)


@pytest.mark.parametrize(
    "dtype, max_value",
    [
        (np.uint8, MAX_VALUES_BY_DTYPE[np.uint8]),
        (np.float32, MAX_VALUES_BY_DTYPE[np.float32]),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        (100, 100, 1),
        (100, 100, 3),
        (100, 100, 7),
    ],
)
@pytest.mark.parametrize(
    "fill_type",
    [
        "random",
        "single_value",
        "channel_specific",
    ],
)
def test_cutout_various_types_and_fills(dtype, max_value, shape, fill_type):
    generator = np.random.default_rng(137)

    img = np.zeros(shape, dtype=dtype)
    holes = [(10, 10, 50, 50)]

    if fill_type == "random":
        fill = "random"
    elif fill_type == "single_value":
        fill = max_value if dtype != np.float32 else 0.5  # Use middle value for float32
    elif fill_type == "channel_specific":
        if len(shape) == 2:  # Grayscale image, no channel dimension
            fill = [max_value] if dtype != np.float32 else [0.5]
        else:
            fill = (
                [i % max_value for i in range(shape[2])]
                if dtype != np.float32
                else [(i / shape[2]) for i in range(shape[2])]
            )

    result_img = fdropout.cutout(img, holes, fill, generator)

    if fill_type == "random":
        assert result_img.dtype == dtype
        # Check if the hole is not all zeros
        assert not np.all(result_img[10:50, 10:50] == 0)
        assert result_img[10:50, 10:50].mean() == pytest.approx(max_value / 2, abs=0.05 * max_value)
        assert result_img[10:50, 10:50].max() == pytest.approx(max_value, abs=0.05 * max_value)
        assert result_img[10:50, 10:50].min() == pytest.approx(0, abs=0.05 * max_value)
    else:
        if isinstance(fill, (list, tuple)):
            expected_fill = np.array(fill, dtype=dtype)
        else:
            expected_fill = np.array([fill] * img.shape[-1], dtype=dtype)

        # Ensure the hole has the correct fill value
        if len(shape) == 2:  # Handle no channel dimension in grayscale
            np.testing.assert_array_equal(result_img[10:50, 10:50], expected_fill[0])
        else:
            for channel_index in range(result_img.shape[-1]):
                np.testing.assert_array_equal(result_img[10:50, 10:50, channel_index], expected_fill[channel_index])


@pytest.mark.parametrize(
    ["boxes", "hole_mask", "expected"],
    [
        # Test case 1: Single box with perfect visible rectangle in middle
        (
            np.array([[10, 20, 14, 24]]),  # box: x1=10, y1=20, x2=14, y2=24
            np.zeros((100, 100), dtype=np.uint8),  # Full image visible
            np.array([[10, 20, 14, 24]]),  # Expected: unchanged as no holes
        ),
        # Test case 2: Single box fully covered by hole
        (
            np.array([[5, 5, 8, 8]]),
            np.ones((100, 100), dtype=np.uint8),  # Full image covered
            np.zeros((0, 4), dtype=np.int32),  # Empty array with correct shape
        ),
        # Test case 3: Box partially covered by hole
        (
            np.array([[10, 10, 20, 20]]),
            np.zeros((100, 100), dtype=np.uint8).copy(),  # Start with all visible
            np.array([[10, 10, 15, 20]]),  # Only left part visible after hole
        ),
        # Test case 4: Multiple boxes with different coverage
        (
            np.array(
                [
                    [0, 0, 10, 10],  # Box 1: fully visible
                    [20, 20, 30, 30],  # Box 2: fully covered
                    [40, 40, 50, 50],  # Box 3: partially covered
                ],
            ),
            np.zeros((100, 100), dtype=np.uint8).copy(),  # Start with all visible
            np.array(
                [
                    [0, 0, 10, 10],  # Box 1: unchanged (no hole)
                    [40, 40, 45, 50],  # Box 3: width reduced (partially covered)
                ],
            ),
        ),
        # Test case 5: Boxes of different sizes
        (
            np.array(
                [
                    [10, 10, 15, 20],  # Tall box: 5x10
                    [30, 30, 50, 40],  # Wide box: 20x10
                    [60, 60, 80, 80],  # Square box: 20x20
                    [90, 90, 92, 98],  # Very thin tall box: 2x8
                ],
            ),
            np.zeros((100, 100), dtype=np.uint8).copy(),
            np.array(
                [
                    [10, 10, 15, 20],  # Tall box: unchanged
                    [30, 30, 40, 40],  # Wide box: right part removed
                    [60, 60, 70, 80],  # Square box: right part removed (not bottom)
                    [90, 90, 92, 98],  # Thin tall box: unchanged
                ],
            ),
        ),
        # Test case 6: Overlapping holes on different sized boxes
        (
            np.array(
                [
                    [10, 10, 30, 20],  # Wide box: 20x10
                    [40, 40, 45, 60],  # Tall box: 5x20
                    [70, 70, 85, 85],  # Square box: 15x15
                ],
            ),
            np.zeros((100, 100), dtype=np.uint8).copy(),  # Start with all visible
            np.array(
                [
                    [10, 10, 20, 20],  # Wide box: right part removed
                    [40, 50, 45, 60],  # Tall box: top part removed
                    [75, 70, 85, 80],  # Square box: left and bottom parts removed
                ],
            ),
        ),
        # Test case 7: Complex hole patterns on different sized boxes
        (
            np.array(
                [
                    [10, 10, 40, 20],  # Wide box: 30x10
                    [50, 50, 55, 80],  # Tall box: 5x30
                    [70, 70, 90, 90],  # Square box: 20x20
                ],
            ),
            np.zeros((100, 100), dtype=np.uint8).copy(),  # Start with all visible
            np.array(
                [
                    [20, 10, 30, 20],  # Wide box: ends removed
                    [50, 60, 55, 70],  # Tall box: top and bottom removed
                    [75, 75, 85, 85],  # Square box: corners removed
                ],
            ),
        ),
    ],
)
def test_resize_boxes_to_visible_area(boxes, hole_mask, expected):
    # Create holes in the mask for specific test cases
    if len(boxes) == 1 and np.array_equal(boxes[0], [10, 10, 20, 20]):
        # For test case 3: create hole in right half of the box
        hole_mask[10:20, 15:20] = 1

    elif len(boxes) == 3 and np.array_equal(boxes[0], [0, 0, 10, 10]):
        # For test case 4: create specific holes
        hole_mask[20:30, 20:30] = 1  # Fully cover second box
        hole_mask[40:50, 45:50] = 1  # Partially cover third box (right part)

    elif len(boxes) == 4:  # Test case 5
        hole_mask[30:40, 40:50] = 1  # Remove right part of wide box
        hole_mask[60:80, 70:80] = 1  # Remove bottom part of square box

    elif len(boxes) == 3 and np.array_equal(boxes[0], [10, 10, 30, 20]):  # Test case 6
        hole_mask[10:20, 20:30] = 1  # Right part of wide box
        hole_mask[40:50, 40:45] = 1  # Top part of tall box
        hole_mask[70:85, 70:75] = 1  # Left part of square box
        hole_mask[80:85, 70:85] = 1  # Bottom part of square box

    elif len(boxes) == 3 and np.array_equal(boxes[0], [10, 10, 40, 20]):  # Test case 7
        # Complex hole patternss
        hole_mask[10:20, 10:20] = 1  # Left part of wide box
        hole_mask[10:20, 30:40] = 1  # Right part of wide box
        hole_mask[50:60, 50:55] = 1  # Top part of tall box
        hole_mask[70:80, 50:55] = 1  # Bottom part of tall box
        hole_mask[70:75, 70:90] = 1  # Top edge of square box
        hole_mask[85:90, 70:90] = 1  # Bottom edge of square box
        hole_mask[70:90, 70:75] = 1  # Left edge of square box
        hole_mask[70:90, 85:90] = 1  # Right edge of square box

    result = fdropout.resize_boxes_to_visible_area(boxes, hole_mask)
    np.testing.assert_array_equal(
        result,
        expected,
        err_msg=f"Expected {expected}, but got {result}",
    )


@pytest.mark.parametrize(
    ["bboxes", "holes", "image_shape", "min_area", "min_visibility", "expected"],
    [
        # Test case 1: No boxes or holes
        (
            np.array([]),  # empty bboxes
            np.array([]),  # empty holes
            (100, 100),
            1.0,
            0.1,
            np.array([]),
        ),
        # Test case 2: Single box, single hole - box remains visible
        (
            np.array([[10, 10, 30, 30]]),  # 20x20 box
            np.array([[15, 15, 20, 20]]),  # 5x5 hole in middle
            (100, 100),
            100,  # min area
            0.5,  # min visibility
            np.array([[10, 10, 30, 30]]),  # box remains as >50% visible
        ),
        # Test case 3: Single box, single hole - box filtered out
        (
            np.array([[10, 10, 20, 20]]),  # 10x10 box
            np.array([[10, 10, 19, 19]]),  # 9x9 hole covering most of box
            (100, 100),
            50,  # min area
            0.5,  # min visibility
            np.array([], dtype=np.float32).reshape(0, 4),  # box removed as <50% visible
        ),
        # Test case 4: Multiple boxes, multiple holes
        (
            np.array(
                [
                    [10, 10, 20, 20],  # box 1: will be filtered out
                    [30, 30, 40, 40],  # box 2: will remain
                    [50, 50, 60, 60],  # box 3: will be resized
                ],
            ),
            np.array(
                [
                    [10, 10, 19, 19],  # hole covering box 1
                    [50, 50, 55, 60],  # hole covering half of box 3
                ],
            ),
            (100, 100),
            25,  # min area
            0.3,  # min visibility
            np.array(
                [
                    [30, 30, 40, 40],  # box 2: unchanged
                    [55, 50, 60, 60],  # box 3: resized to visible part
                ],
            ),
        ),
        # Test case 5: Edge cases with box sizes
        (
            np.array(
                [
                    [0, 0, 10, 10],  # box at edge
                    [90, 90, 100, 100],  # box at other edge
                    [45, 45, 55, 55],  # box in middle
                ],
            ),
            np.array(
                [
                    [0, 0, 5, 10],  # partial hole for first box
                    [95, 95, 100, 100],  # small hole for second box
                    [45, 45, 55, 50],  # partial hole for middle box
                ],
            ),
            (100, 100),
            20,  # min area
            0.4,  # min visibility
            np.array(
                [
                    [5, 0, 10, 10],  # first box resized from left
                    [90, 90, 100, 100],  # second box unchanged (hole too small)
                    [45, 50, 55, 55],  # middle box resized from top
                ],
            ),
        ),
        (
            np.array(
                [
                    [10, 10, 15, 30],  # Tall thin box: 5x20
                    [30, 30, 60, 40],  # Wide short box: 30x10
                    [50, 50, 70, 70],  # Square box: 20x20
                    [80, 80, 82, 98],  # Very thin tall box: 2x18
                    [90, 90, 100, 95],  # Regular box: 10x5
                ],
            ),
            np.array(
                [
                    [10, 20, 15, 25],  # Middle hole in tall thin box
                    [45, 30, 60, 40],  # Right half of wide box
                    [50, 50, 70, 60],  # Top half of square box
                    [80, 85, 82, 90],  # Middle section of very thin box
                    [95, 90, 100, 95],  # Right half of regular box
                ],
            ),
            (100, 100),
            10,  # min area
            0.3,  # min visibility
            np.array(
                [
                    [10, 10, 15, 30],  # Top part of tall thin box
                    [30, 30, 45, 40],  # Left part of wide box
                    [50, 60, 70, 70],  # Bottom part of square box
                    [80, 80, 82, 98],  # Top part of thin tall box
                    [90, 90, 95, 95],  # Left part of regular box
                ],
            ),
        ),
        # Test case 7: Mixed visibility ratios
        (
            np.array(
                [
                    [10, 10, 30, 20],  # Wide box: 20x10
                    [40, 40, 50, 60],  # Tall box: 10x20
                    [70, 70, 90, 90],  # Square box: 20x20
                    [5, 80, 15, 95],  # Another tall box: 10x15
                ],
            ),
            np.array(
                [
                    [10, 10, 15, 20],  # Small hole (25% coverage)
                    [40, 40, 50, 45],  # Small hole (25% coverage)
                    [70, 70, 90, 80],  # Large hole (50% coverage)
                    [5, 80, 15, 90],  # Large hole (66% coverage)
                ],
            ),
            (100, 100),
            50,  # min area
            0.6,  # min visibility - strict
            np.array(
                [
                    [15, 10, 30, 20],  # Box 1: remains with resize
                    [40, 45, 50, 60],  # Box 2: remains with resize
                ],
            ),
        ),
        # Test case 8: Corner and edge cases
        (
            np.array(
                [
                    [0, 0, 20, 10],  # Top edge box
                    [90, 0, 100, 20],  # Top right corner box
                    [0, 90, 10, 100],  # Bottom left corner box
                    [50, 95, 70, 100],  # Bottom edge box
                ],
            ),
            np.array(
                [
                    [0, 0, 10, 10],  # Top left corner hole
                    [95, 0, 100, 20],  # Right edge hole
                    [0, 95, 10, 100],  # Bottom left corner hole
                    [50, 98, 70, 100],  # Small bottom edge hole
                ],
            ),
            (100, 100),
            30,  # min area
            0.5,  # min visibility
            np.array(
                [
                    [10, 0, 20, 10],  # Right half remains
                    [90, 0, 95, 20],  # Left part remains
                    [0, 90, 10, 95],  # Bottom left corner hole
                    [50, 95, 70, 98],  # Top part remains
                ],
            ),
        ),  # Test case for tall/vertical boxes
        (
            np.array(
                [
                    [10, 10, 15, 40],  # Tall thin box: 5x30
                    [30, 10, 35, 50],  # Another tall box: 5x40
                    [50, 20, 55, 80],  # Very tall box: 5x60
                ],
            ),
            np.array(
                [
                    [10, 20, 15, 30],  # Middle hole in first box
                    [30, 30, 35, 40],  # Middle hole in second box
                    [50, 40, 55, 60],  # Middle hole in third box
                ],
            ),
            (100, 100),
            10,  # min area
            0.4,  # min visibility
            np.array(
                [
                    [10, 10, 15, 40],  # Top part of first box
                    [30, 10, 35, 50],  # Top part of second box
                    [50, 20, 55, 80],  # Top part of third box
                ],
            ),
        ),
    ],
)
def test_filter_bboxes_by_holes(bboxes, holes, image_shape, min_area, min_visibility, expected):
    if len(bboxes) > 0:
        bboxes = bboxes.astype(np.float32)
    if len(expected) > 0:
        expected = expected.astype(np.float32)

    result = fdropout.filter_bboxes_by_holes(bboxes, holes, image_shape, min_area, min_visibility)
    np.testing.assert_array_almost_equal(
        result,
        expected,
        err_msg=f"Expected {expected}, but got {result}",
    )


@pytest.mark.parametrize(
    ["mask", "num_points", "expected"],
    [
        # Single object in center
        (
            np.array(
                [[0] * 100] * 40  # Top padding
                + [[0] * 35 + [1] * 30 + [0] * 35] * 30  # Circle
                + [[0] * 100] * 40,  # Bottom padding
                dtype=np.uint8,
            ),
            3,
            {
                "points_shape": (3, 2),
                "sizes_shape": (3,),
                "approx_size": np.sqrt(30 * 30),  # sqrt of circle area
            },
        ),
        # Two separate objects - vertical bars
        (
            np.array([[0] * 20 + [1] * 10 + [0] * 40 + [2] * 10 + [0] * 20] * 100, dtype=np.uint8),
            2,
            {
                "points_shape": (4, 2),  # 2 objects × 2 points each
                "sizes_shape": (4,),
                "approx_size": np.sqrt(10 * 100),  # sqrt of bar area
            },
        ),
        # Empty mask
        (
            np.zeros((128, 128), dtype=np.uint8),
            1,
            None,
        ),
        # Large rectangular object
        (
            np.array(
                [[0] * 128] * 32  # Top padding
                + [[0] * 32 + [1] * 64 + [0] * 32] * 64  # Rectangle
                + [[0] * 128] * 32,  # Bottom padding
                dtype=np.uint8,
            ),
            5,
            {
                "points_shape": (5, 2),
                "sizes_shape": (5,),
                "approx_size": np.sqrt(64 * 64),  # sqrt of rectangle area
            },
        ),
    ],
)
def test_sample_points_from_components(mask, num_points, expected):
    random_generator = np.random.Generator(np.random.PCG64(137))
    result = fdropout.sample_points_from_components(mask, num_points, random_generator)

    if expected is None:
        assert result is None
    else:
        points, sizes = result
        assert points.shape == expected["points_shape"]
        assert sizes.shape == expected["sizes_shape"]

        # Check points are within bounds
        assert np.all((points >= 0) & (points < mask.shape[0]))

        # Check points are on foreground pixels
        for x, y in points:
            assert mask[y, x] > 0  # Any non-zero value is foreground

        # Check sizes are approximately correct (allowing for small numerical differences)
        np.testing.assert_allclose(sizes, expected["approx_size"], rtol=0.1, atol=1e-8, equal_nan=False)

        # Check all sizes for same component are identical
        if len(sizes) > 1:
            # For masks with single component, all sizes should be the same
            if np.sum(np.unique(mask) > 0) == 1:
                np.testing.assert_allclose(sizes, sizes[0], rtol=1e-5, atol=1e-8, equal_nan=False)


@pytest.mark.parametrize(
    ["mask", "num_points", "expected"],
    [
        # Single large object (circle)
        (
            np.array(
                [[0] * 100] * 35
                + [[0] * 30 + [1] * 40 + [0] * 30] * 40  # Circle
                + [[0] * 100] * 35,
                dtype=np.uint8,
            ),
            3,
            {
                "num_points": 3,
                "component_area": 40 * 40,  # Approximate circle area
                "num_components": 1,
            },
        ),
        # Two objects of different sizes
        (
            np.array(
                [[0] * 128] * 20
                + [[0] * 20 + [1] * 40 + [0] * 28 + [1] * 20 + [0] * 20] * 60  # Two rectangles
                + [[0] * 128] * 20,
                dtype=np.uint8,
            ),
            2,
            {
                "num_points": 4,  # 2 points × 2 components
                "component_areas": [40 * 60, 20 * 60],  # Areas of both rectangles
                "num_components": 2,
                "expect_different_sizes": True,
            },
        ),
        # Two objects of same size
        (
            np.array(
                [[0] * 100] * 20 + [[0] * 25 + [1] * 10 + [0] * 30 + [1] * 10 + [0] * 25] * 60 + [[0] * 100] * 20,
                dtype=np.uint8,
            ),
            4,
            {
                "num_points": 8,  # 4 points × 2 components
                "component_areas": [10 * 60, 10 * 60],
                "num_components": 2,
                "expect_different_sizes": False,
            },
        ),
        # Empty mask
        (
            np.zeros((128, 128), dtype=np.uint8),
            2,
            None,
        ),
    ],
)
def test_sample_points_from_components_multiple_components(mask, num_points, expected):
    """Test sampling points from connected components.

    Verifies:
    1. Correct number of points sampled
    2. Points are within component boundaries
    3. Component sizes are correctly calculated
    4. Points are properly distributed across components
    """
    random_generator = np.random.Generator(np.random.PCG64(42))
    result = fdropout.sample_points_from_components(mask, num_points, random_generator)

    if expected is None:
        assert result is None
        return

    points, sizes = result

    assert len(points) == expected["num_points"]
    assert len(sizes) == expected["num_points"]
    assert points.shape[1] == 2  # (x, y) coordinates

    # Verify points are within mask bounds
    assert np.all(points[:, 0] >= 0) and np.all(points[:, 0] < mask.shape[1])  # x coordinates
    assert np.all(points[:, 1] >= 0) and np.all(points[:, 1] < mask.shape[0])  # y coordinates

    # Verify points are on foreground
    for x, y in points:
        assert mask[y, x] > 0, f"Point ({x}, {y}) is not on foreground"

    # Verify component sizes
    if "component_area" in expected:
        # Single component case
        expected_size = np.sqrt(expected["component_area"])
        np.testing.assert_allclose(sizes, expected_size, rtol=0.1, atol=1e-8, equal_nan=False)
    else:
        # Multiple components case
        expected_sizes = [np.sqrt(area) for area in expected["component_areas"]]
        unique_sizes = np.unique(sizes)

        if expected.get("expect_different_sizes", True):
            # Components should have different sizes
            assert len(unique_sizes) == expected["num_components"]
        else:
            # Components can have the same size
            assert len(unique_sizes) <= expected["num_components"]

        # Check that sizes match expected values
        for size in unique_sizes:
            assert any(np.isclose(size, exp_size, rtol=0.1) for exp_size in expected_sizes)


def test_grid_dropout_accepts_equal_unit_size_range():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    transform = A.Compose([A.GridDropout(ratio=0.5, unit_size_range=(8, 8), p=1.0)])

    result = transform(image=image)

    assert result["image"].shape == image.shape


@pytest.mark.parametrize(
    ["bboxes", "dropout_mask", "image_shape", "min_area", "min_visibility", "expected_count"],
    [
        # Float coordinates: box [10.3, 20.7, 30.9, 40.2] should be treated as
        # covering pixels 10–30 wide and 20–41 tall (floor/ceil).  The dropout mask
        # covers none of the box, so it must be kept.
        (
            np.array([[10.3, 20.7, 30.9, 40.2]], dtype=np.float32),
            np.zeros((100, 100), dtype=bool),
            (100, 100),
            1,
            0.1,
            1,
        ),
        # Box that extends past the right and bottom image edges – should be clipped
        # and still counted correctly rather than raising IndexError.
        (
            np.array([[80.0, 80.0, 120.0, 120.0]], dtype=np.float32),
            np.zeros((100, 100), dtype=bool),
            (100, 100),
            1,
            0.1,
            1,
        ),
        # Fully negative coordinates – box lies entirely outside the image, so after
        # clamping it becomes degenerate (area 0) and must be dropped.
        (
            np.array([[-30.0, -20.0, -5.0, -3.0]], dtype=np.float32),
            np.zeros((100, 100), dtype=bool),
            (100, 100),
            1,
            0.1,
            0,
        ),
        # Box crossing the left/top edges (partially outside).  Only the in-image
        # portion is covered; because the dropout mask is empty it should survive.
        (
            np.array([[-10.0, -10.0, 20.0, 20.0]], dtype=np.float32),
            np.zeros((100, 100), dtype=bool),
            (100, 100),
            1,
            0.1,
            1,
        ),
        # Out-of-bounds box where dropout mask fully covers the clipped region –
        # box must be filtered out.
        (
            np.array([[80.0, 80.0, 120.0, 120.0]], dtype=np.float32),
            np.ones((100, 100), dtype=bool),
            (100, 100),
            1,
            0.1,
            0,
        ),
    ],
)
def test_mask_dropout_bboxes_edge_cases(
    bboxes: np.ndarray,
    dropout_mask: np.ndarray,
    image_shape: tuple[int, int],
    min_area: float,
    min_visibility: float,
    expected_count: int,
) -> None:
    result = fdropout.mask_dropout_bboxes(bboxes, dropout_mask, image_shape, min_area, min_visibility)
    assert len(result) == expected_count, f"Expected {expected_count} boxes, got {len(result)}: {result}"


def test_mask_dropout_bboxes_float_coords_dropped_area_accuracy() -> None:
    """Floor/ceil rounding must give correct dropped-area counts on fractional boxes."""
    image_shape = (100, 100)
    dropout_mask = np.zeros(image_shape, dtype=bool)
    dropout_mask[20:30, 10:20] = True  # 10×10 dropped region

    # Box exactly covers the dropout region with fractional coordinates.
    # After floor/ceil: x_min=10, y_min=20, x_max=20, y_max=30 → box_area=100, dropped=100
    bboxes = np.array([[10.0, 20.0, 20.0, 30.0]], dtype=np.float32)
    result = fdropout.mask_dropout_bboxes(bboxes, dropout_mask, image_shape, min_area=1, min_visibility=0.01)
    assert len(result) == 0, "Fully occluded box should be removed"

    # Box with fractional edges that just clip the dropout region.
    # x_min=floor(9.8)=9, x_max=ceil(15.3)=16, y_min=floor(19.6)=19, y_max=ceil(25.2)=26
    # box_area=(16-9)*(26-19)=49; dropped pixels = mask[19:26, 9:16] = mask[20:26, 10:16] = 36
    bboxes_frac = np.array([[9.8, 19.6, 15.3, 25.2]], dtype=np.float32)
    result_frac = fdropout.mask_dropout_bboxes(
        bboxes_frac,
        dropout_mask,
        image_shape,
        min_area=1,
        min_visibility=0.01,
    )
    assert len(result_frac) == 1, "Partially visible box should be kept"


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [3, 5])
def test_volume_grayscale_holes_preserve_singleton_width(dtype, channels):
    source = np.arange(2 * 5 * 7 * channels, dtype=np.uint8).reshape(2, 5, 7, channels)
    if dtype != np.uint8:
        source = source.astype(dtype) / 255
    holes = np.array([[2, 1, 3, 4]])
    expected = np.stack([fdropout.fill_holes_with_grayscale(frame.copy(), holes) for frame in source])
    destination = source.copy()

    result = fdropout.fill_volume_holes_with_grayscale(destination, holes)

    assert result is destination
    assert result.shape == source.shape
    assert result.dtype == source.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8])
def test_sample_points_retains_seeded_component_and_pixel_order(dtype):
    mask = np.array(
        [[1, 1, 0, 0, 1], [1, 0, 0, 1, 1], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
        dtype=dtype,
    )
    result = fdropout.sample_points_from_components(mask, 3, np.random.default_rng(137))
    assert result is not None
    points, sizes = result
    expected_points = [[1, 0], [0, 1], [0, 0], [4, 0], [4, 1], [3, 1], [0, 3], [0, 3], [0, 3]]
    np.testing.assert_array_equal(points, expected_points)
    np.testing.assert_array_equal(sizes, np.asarray([np.sqrt(3)] * 6 + [1] * 3, dtype=np.float32))


def _inpaint_reference(image: np.ndarray, mask: np.ndarray, radius: int, method: int) -> np.ndarray:
    """OpenCV inpainting of `image`, with an axis of length one doubled so that OpenCV stays inside the array."""
    height, width = image.shape[:2]
    repeats = (2 if height == 1 else 1, 2 if width == 1 else 1)
    doubled = np.tile(image, repeats + (1,) * (image.ndim - 2))
    return cv2.inpaint(doubled, np.tile(mask, repeats), radius, method)[:height, :width]


@pytest.mark.parametrize("shape", [(7, 11, 3), (7, 1, 3), (7, 1, 1), (7, 1), (1, 7, 3), (1, 7, 1)])
@pytest.mark.parametrize(
    ("mask_dtype", "foreground_value"),
    [(np.bool_, True), (np.uint8, 137), (np.int64, 256)],
)
def test_inpaint_dropout_mask_preserves_dtype_and_spatial_axes(shape, mask_dtype, foreground_value):
    image = np.random.default_rng(137).integers(0, 256, shape, dtype=np.uint8)
    mask = np.zeros(shape[:2], dtype=mask_dtype)
    mask[min(3, shape[0] - 1), min(3, shape[1] - 1)] = foreground_value
    reference_mask = (mask != 0).astype(np.uint8) * 255
    if image.ndim == 3 and image.shape[-1] == 3:
        expected = _inpaint_reference(image, reference_mask, 3, cv2.INPAINT_TELEA)
    else:
        color = cv2.cvtColor(image.reshape(shape[:2]), cv2.COLOR_GRAY2BGR)
        inpainted = _inpaint_reference(color, reference_mask, 3, cv2.INPAINT_TELEA)
        expected = cv2.cvtColor(inpainted, cv2.COLOR_BGR2GRAY).reshape(*shape[:2], 1)

    result = fdropout.apply_inpainting_to_mask(image, mask, "inpaint_telea")

    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("method", [cv2.INPAINT_TELEA, cv2.INPAINT_NS])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("shape", [(40, 1), (1, 40), (1, 1)])
def test_inpaint_of_thin_image_stays_inside_the_array(shape, dtype, method):
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, shape).astype(dtype)
    mask = (rng.random(shape) < 0.3).astype(np.uint8)

    result = fdropout.inpaint(image, mask, 3, method)

    np.testing.assert_array_equal(result, _inpaint_reference(image, mask, 3, method))
    assert result.flags.c_contiguous


@pytest.mark.parametrize("fill", ["inpaint_telea", "inpaint_ns"])
@pytest.mark.parametrize(("dtype", "channels"), [(np.uint8, 3), (np.float32, 1), (np.float32, 3)])
def test_mask_dropout_inpaints_thin_image(dtype, channels, fill):
    image = np.random.default_rng(137).random((40, 1, channels), dtype=np.float32)
    image = (image * 255).astype(np.uint8) if dtype is np.uint8 else image
    mask = np.zeros((40, 1), dtype=np.uint8)
    mask[37:] = 1
    transform = A.Compose([A.MaskDropout(max_objects_range=(1, 1), fill=fill, p=1.0)], seed=137)

    result = transform(image=image, mask=mask)["image"]

    method = cv2.INPAINT_TELEA if fill == "inpaint_telea" else cv2.INPAINT_NS
    working = image if dtype is np.uint8 or channels == 1 else np.round(image * 255).astype(np.uint8)
    expected = _inpaint_reference(working, mask * 255, 1, method).reshape(image.shape)
    if working.dtype != dtype:
        expected = np.where(mask[..., None] != 0, expected.astype(np.float32) / 255, image)
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=0)


def _reference_label(mask, return_num=False, connectivity=2):
    """Class discovery through unique and an equality copy, kept as an independent oracle."""
    values = np.unique(mask[mask != 0])
    if not values.size:
        labeled = np.zeros_like(mask, dtype=np.int32)
        return (labeled, 0) if return_num else labeled
    cv2_connectivity = 4 if connectivity == 1 else 8
    num_labels, labels = cv2.connectedComponents(mask == values[0], connectivity=cv2_connectivity)
    labeled = labels.reshape(mask.shape)
    return (labeled, num_labels - 1) if return_num else labeled


@pytest.mark.parametrize("shape", [(1, 1), (1, 50), (50, 1), (64, 64), (129, 257)])
@pytest.mark.parametrize("density", [0.0, 0.01, 0.3, 0.9, 1.0])
@pytest.mark.parametrize("view", ["plain", "flipped_rows", "flipped_columns", "fortran"])
@pytest.mark.parametrize("connectivity", [1, 2])
def test_boolean_label_matches_class_discovery_bytes(shape, density, view, connectivity) -> None:
    mask = np.random.default_rng(137).random(shape) < density
    mask = {
        "plain": mask,
        "flipped_rows": mask[::-1],
        "flipped_columns": mask[:, ::-1],
        "fortran": np.asfortranarray(mask),
    }[view]
    before = mask.copy()

    labeled, count = cv_label(mask, return_num=True, connectivity=connectivity)

    expected, expected_count = _reference_label(mask, return_num=True, connectivity=connectivity)
    np.testing.assert_array_equal(labeled, expected, strict=True)
    assert count == expected_count
    assert labeled.dtype == np.int32
    np.testing.assert_array_equal(mask, before, strict=True)
    np.testing.assert_array_equal(cv_label(mask, connectivity=connectivity), expected, strict=True)


def test_boolean_label_skips_class_discovery_but_integer_masks_keep_it(monkeypatch) -> None:
    unique_calls = []
    original = np.unique

    def recording(*args, **kwargs):
        unique_calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "unique", recording)
    boolean = np.random.default_rng(1).random((32, 32)) < 0.3

    cv_label(boolean)
    assert unique_calls == []

    classes = np.zeros((32, 32), dtype=np.uint8)
    classes[:8, :8] = 1
    classes[16:, 16:] = 2
    labeled, count = cv_label(classes, return_num=True)
    assert unique_calls == [1]
    assert count == 2
    assert set(np.unique(labeled)) == {0, 1, 2}


def test_mask_dropout_with_boolean_mask_is_seed_stable_end_to_end() -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    mask = rng.random((96, 96)) < 0.1

    first = A.Compose([A.MaskDropout(p=1)], seed=137)(image=image, mask=mask)
    second = A.Compose([A.MaskDropout(p=1)], seed=137)(image=image, mask=mask)

    np.testing.assert_array_equal(first["image"], second["image"], strict=True)
    np.testing.assert_array_equal(first["mask"], second["mask"], strict=True)


@pytest.mark.parametrize("num_selected", [0, 1, 5, 11, 12, 13, 40])
@pytest.mark.parametrize("num_labels", [40, 60])
def test_select_labels_matches_one_equality_pass_per_label(num_selected: int, num_labels: int) -> None:
    rng = np.random.default_rng(num_selected + num_labels)
    label_image = rng.integers(0, num_labels + 1, (37, 41), dtype=np.int32)
    selected = [int(v) for v in rng.choice(np.arange(1, num_labels + 1), size=num_selected, replace=False)]

    result = fdropout.select_labels(label_image, selected, num_labels)

    expected = np.zeros(label_image.shape, dtype=bool)
    for label_index in selected:
        expected |= label_image == label_index
    np.testing.assert_array_equal(result, expected, strict=True)


def test_select_labels_all_selected_equals_foreground() -> None:
    label_image = np.random.default_rng(0).integers(0, 31, (20, 20), dtype=np.int32)

    result = fdropout.select_labels(label_image, list(range(1, 31)), 30)

    np.testing.assert_array_equal(result, label_image > 0, strict=True)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("fill", ["inpaint_telea", "inpaint_ns", "random"])
def test_fill_masked_holes_does_not_modify_the_input_and_keeps_unmasked_pixels(dtype, fill: str) -> None:
    rng = np.random.default_rng(5)
    base = rng.random((40, 50, 3), dtype=np.float32)
    image = (base * 255).astype(np.uint8) if dtype == np.uint8 else base.astype(dtype)
    before = image.copy()
    dropout_mask = rng.random((40, 50)) < 0.15

    result = fdropout.fill_masked_holes(image, np.array([[0, 0, 50, 40]]), dropout_mask, fill, np.random.default_rng(1))

    np.testing.assert_array_equal(image, before, strict=True)
    assert not np.shares_memory(result, image)
    np.testing.assert_array_equal(result[~dropout_mask], image[~dropout_mask], strict=True)
    assert result.shape == image.shape
    assert result.dtype == image.dtype


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("fill", ["inpaint_telea", "inpaint_ns"])
def test_cutout_inpainting_leaves_the_input_untouched_and_returns_new_storage(dtype, channels: int, fill: str) -> None:
    rng = np.random.default_rng(channels)
    base = rng.random((48, 52, channels), dtype=np.float32)
    image = (base * 255).astype(np.uint8) if dtype == np.uint8 else base.astype(dtype)
    before = image.copy()
    holes = np.array([[3, 4, 20, 18], [30, 10, 50, 40]])

    result = fdropout.cutout(image, holes, fill, np.random.default_rng(0))

    np.testing.assert_array_equal(image, before, strict=True)
    assert not np.shares_memory(result, image)
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    outside = np.ones(image.shape[:2], dtype=bool)
    for x_min, y_min, x_max, y_max in holes:
        outside[y_min:y_max, x_min:x_max] = False
    np.testing.assert_array_equal(result[outside], image[outside], strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("transpose", [False, True])
def test_dropout_visibility_mask_cells(dtype: type[np.floating], transpose: bool) -> None:
    half = dtype(0.5)
    xs = [
        np.nextafter(-half, dtype(-1)),
        -0.5,
        -0.25,
        np.nextafter(half, dtype(0)),
        half,
        np.nextafter(half, dtype(1)),
        3.49,
        3.5,
        3.51,
        4.49,
        4.5,
        4.51,
        5.5,
        np.nextafter(dtype(5.5), dtype(6)),
        1e30,
        np.nan,
        np.inf,
        -np.inf,
    ]
    # The singleton axis is centered at zero. The other axis has six pixels.
    mask = np.array([[0, 1, 0, 0, 1, 0]], dtype=np.uint8)
    points = np.zeros((len(xs), 8), dtype=dtype)[:, ::2]
    points[:, 0] = xs
    points[:, 2] = np.arange(len(xs))
    points[:, 3] = 137
    if transpose:
        mask = mask.T
        points[:, :2] = points[:, 1::-1]
    original = points.copy()
    points.flags.writeable = mask.flags.writeable = False

    result = fdropout.mask_dropout_keypoints(points, mask)

    np.testing.assert_array_equal(result, original[[1, 2, 3, 6, 10, 11, 12]])
    assert result.dtype == dtype
    assert not np.shares_memory(result, points)
    np.testing.assert_array_equal(fdropout.mask_dropout_keypoints(points, np.zeros_like(mask)), original[1:13])
    assert fdropout.mask_dropout_keypoints(points, np.ones_like(mask)).shape == (0, 4)
    assert fdropout.mask_dropout_keypoints(points, mask[:0]).shape == (0, 4)
    assert fdropout.mask_dropout_keypoints(points, mask[:, :0]).shape == (0, 4)
    empty = points[:0]
    assert fdropout.mask_dropout_keypoints(empty, mask) is empty
    np.testing.assert_array_equal(points, original)

    # Exercise the all-in-frame lookup with both contiguous and strided boolean masks.
    inside = np.tile(points[1:13], (2, 1))
    expected = np.tile(original[[1, 2, 3, 6, 10, 11, 12]], (2, 1))
    binary = mask.astype(bool)
    for support in (binary, np.stack((binary, ~binary), axis=-1)[..., 0]):
        support.flags.writeable = inside.flags.writeable = False
        np.testing.assert_array_equal(fdropout.mask_dropout_keypoints(inside, support), expected, strict=True)


@pytest.mark.parametrize("width", [1025, 1026])
@pytest.mark.parametrize("transpose", [False, True])
def test_dropout_visibility_mask_cells_preserve_last_integer_center(width: int, transpose: bool) -> None:
    # In float16, 1024.5 rounds to 1024. An extra column prevents clamping from hiding a step to 1025.
    mask = np.zeros((2, width), dtype=bool)
    mask[0, 1024] = True
    points = np.array([[1023, 0], [1023.5, 0], [1024, 0], [1024, 0.5], [1024, 1.5]], dtype=np.float16)
    if transpose:
        mask = mask.T
        points = points[:, ::-1]

    sparse = fdropout.mask_dropout_keypoints(points, mask)
    np.testing.assert_array_equal(sparse, points[[0, 3, 4]], strict=True)

    # Four copies cross the 16-point limit for the sparse lookup.
    dense = fdropout.mask_dropout_keypoints(np.tile(points, (4, 1)), mask)
    np.testing.assert_array_equal(dense, np.tile(sparse, (4, 1)), strict=True)


@pytest.mark.skipif(np.intp(0).itemsize < 8, reason="Virtual frame requires 64-bit indexing")
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    ("width", "dtype"),
    [
        (2**52, np.float64),
        (2**52 + 1, np.float64),
        (2**52 + 2, np.float64),
        (2**53 + 1, np.int64),
        (2**53 + 1, np.uint64),
    ],
)
def test_dropout_visibility_virtual_frame(width: int, dtype: type[np.generic], transpose: bool) -> None:
    # The last center is inside, the next center is outside, even if width - 0.5 rounds to width.
    shape = (width, 1) if transpose else (1, width)
    visible = np.broadcast_to(False, shape)
    hidden = np.broadcast_to(True, shape)
    points = np.zeros((18, 3), dtype=dtype)
    points[:, 1 if transpose else 0] = np.tile([width, width - 1, width - 2], 6)
    points[:, 2] = np.arange(len(points))
    points.flags.writeable = False
    last = [0, width - 1, 1, width] if transpose else [width - 1, 0, width, 1]
    holes = np.tile(np.array(last, dtype=np.int64), (9, 1))

    for rows in (points[:1], points[1:2], points[:16], points[:17]):
        # A mask rejects out-of-frame points. A hole removes only the pixel it covers.
        inside = rows[rows[:, 2] % 3 != 0]
        np.testing.assert_array_equal(fdropout.mask_dropout_keypoints(rows, visible), inside, strict=True)
        assert fdropout.mask_dropout_keypoints(rows, hidden).shape == (0, 3)
        for rectangles in (holes[:1], holes):
            result = fdropout._filter_keypoints_in_holes(rows, rectangles, shape=shape)
            np.testing.assert_array_equal(result, rows[rows[:, 2] % 3 != 1], strict=True)


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52 or np.intp(0).itemsize < 8, reason="Requires wider half pixels")
@pytest.mark.parametrize(("width", "dtype"), [(2**52 + 2, np.int64), (2**53 + 1, np.uint64)])
def test_dropout_visibility_virtual_frame_exact_tie(width: int, dtype: type[np.generic]) -> None:
    edge = np.longdouble(width) - np.longdouble(0.5)
    points = np.array([[edge, 0], [np.nextafter(edge, np.longdouble(width)), 0], [np.nan, 0], [np.inf, 0]])
    mask = np.broadcast_to(False, (1, width))
    holes = np.array([[width - 1, 0, width, 1]], dtype=dtype)

    np.testing.assert_array_equal(fdropout.mask_dropout_keypoints(points, mask), points[:1], strict=True)
    np.testing.assert_array_equal(fdropout._filter_keypoints_in_holes(points, holes, shape=mask.shape), points[1:])

    # Exercise the vector comparison when the outer tie is itself the maximum.
    ties = np.repeat(points[:1], 12, axis=0)
    np.testing.assert_array_equal(fdropout._filter_keypoints_in_holes(ties, holes, shape=mask.shape), ties[:0])


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    "rectangles",
    [
        [(4, 1, 5, 2)],
        [(1, 0, 5, 2), (4, 1, 6, 3)],
        [(0, 1, 4, 2), (4, 1, 5, 2)],
        [(4, 1, 4, 2)],
        [],
        [(0, 0, 6, 3)],
        [(0, 0, 7, 3)],
    ],
)
def test_dropout_visibility_rectangles(rectangles: list[tuple[int, int, int, int]], transpose: bool) -> None:
    holes = np.array(rectangles, dtype=np.int32).reshape(-1, 4)
    xs = [-0.5, 0, np.nextafter(0.5, 0), 0.5, 3.49, 3.5, 3.75, 4, 4.49, 4.5, 4.75, 5, 5.5]
    pixels = np.array([0, 0, 0, 1, 3, 4, 4, 4, 4, 5, 5, 5, 6])
    points = np.ones((len(xs), 8), dtype=np.float64)[:, ::2]
    points[:, 0] = xs
    points[:, 2] = np.arange(len(xs))
    erased = np.zeros((3, 7), dtype=bool)
    if transpose:
        points[:, :2] = points[:, 1::-1]
        holes = holes[:, [1, 0, 3, 2]]
        erased = erased.T
    for x1, y1, x2, y2 in holes:
        erased[y1:y2, x1:x2] = True
    keep = ~erased[pixels, 1] if transpose else ~erased[1, pixels]
    original = points.copy()
    points.flags.writeable = holes.flags.writeable = False

    result = fdropout.filter_keypoints_in_holes(points, holes)

    np.testing.assert_array_equal(result, original[keep])
    assert result.dtype == points.dtype
    assert not np.shares_memory(points, result)
    np.testing.assert_array_equal(points, original)
    empty = points[:0]
    assert fdropout.filter_keypoints_in_holes(keypoints=empty, holes=holes) is empty


@pytest.mark.parametrize("count", [4, 8, 9, 16])
def test_dropout_visibility_slice_union(count: int) -> None:
    holes = np.array([[-3, -3, -1, 6], [5, 1, 9, 3], [-9, 0, 1, 1], [-1, 0, 2, 2]], dtype=np.int32)
    holes = np.resize(holes, (count, 4))
    erased = np.zeros((4, 7), dtype=bool)
    for x1, y1, x2, y2 in holes:
        erased[y1:y2, x1:x2] = True
    y, x = np.indices(erased.shape)
    points = np.column_stack((x.ravel(), y.ravel(), np.arange(erased.size))).astype(np.float32)
    outside = np.array([[-1, 0, 28], [7, 1, 29], [5, 4, 30]], dtype=np.float32)
    expected = np.vstack((points[~erased.ravel()], outside))
    points = np.vstack((points, outside))
    points.flags.writeable = holes.flags.writeable = False

    result = fdropout._filter_keypoints_in_holes(points, holes, shape=(4, 7, 3))

    np.testing.assert_array_equal(result, expected)
    # Without a frame the same negative bounds remain literal coordinates.
    np.testing.assert_array_equal(fdropout.filter_keypoints_in_holes(outside, holes), outside[2:])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("transpose", [False, True])
def test_dropout_visibility_scalar_and_vector(dtype: type[np.floating], transpose: bool) -> None:
    # Check each point alone as well as in a group, with one slice and with overlapping slices.
    before = np.nextafter(dtype(0.5), dtype(0))
    after = np.nextafter(dtype(2.5), dtype(3))
    xs = [-0.5, before, 0.5, 1.25, 2.5, after, -1, 10000, np.nan, np.inf, -np.inf]
    points = np.zeros((2 * len(xs), 6), dtype=dtype)[:, ::2]
    points[:, 0] = np.tile(xs, 2)
    points[:, 2] = np.tile(np.arange(len(xs)), 2)
    mask = np.array([[0, 1, 1]], dtype=np.uint8)
    holes = np.array([[-2, 0, 4, 1], [2, 0, 3, 1]], dtype=np.int32)
    literal = np.array([[1, 0, 3, 1]], dtype=np.int32)
    if transpose:
        points[:, :2] = points[:, 1::-1]
        mask = mask.T
        holes = holes[:, [1, 0, 3, 2]]
        literal = literal[:, [1, 0, 3, 2]]
    points.flags.writeable = mask.flags.writeable = holes.flags.writeable = False

    # Cross the direct-loop limit independently for points and rectangles.
    tiled = np.tile(holes, (6, 1))
    # A positive stop of 3 reaches the shorter side only. The point at 2.5 belongs to the last pixel.
    positive = np.tile(literal, (12, 1))
    frame = (3, 5) if transpose else (5, 3)
    for rows in (points, points[:12], points[:11], points[:2], *(points[i : i + 1] for i in range(len(xs)))):
        visible = fdropout.mask_dropout_keypoints(rows, mask)
        np.testing.assert_array_equal(visible, rows[rows[:, 2] < 2], strict=True)
        assert not np.shares_memory(rows, visible)
        assert fdropout.mask_dropout_keypoints(rows, mask[:0]).shape == (0, 3)
        direct = fdropout.filter_keypoints_in_holes(rows, literal)
        np.testing.assert_array_equal(direct, rows[~np.isin(rows[:, 2], [2, 3])], strict=True)
        interior = fdropout._filter_keypoints_in_holes(rows, positive, shape=(5, 5))
        np.testing.assert_array_equal(interior, direct, strict=True)
        at_edge = fdropout._filter_keypoints_in_holes(rows, positive, shape=frame)
        np.testing.assert_array_equal(at_edge, rows[~np.isin(rows[:, 2], [2, 3, 4])], strict=True)
        for rectangles in (holes[:1], holes, tiled[:11], tiled):
            outside = fdropout._filter_keypoints_in_holes(rows, rectangles, shape=mask.shape)
            np.testing.assert_array_equal(outside, rows[~np.isin(rows[:, 2], [2, 3, 4])], strict=True)
            assert not np.shares_memory(rows, outside)


@pytest.mark.parametrize(("start", "dtype"), [(2**52, np.float64), (2**53 - 1, np.int64), (2**53, np.int64)])
@pytest.mark.parametrize("transpose", [False, True])
def test_dropout_visibility_large_integer_centers(start: int, dtype: type[np.generic], transpose: bool) -> None:
    # At 2**52 float64 loses the midpoint. At 2**53 it also loses the next integer.
    points = np.array([[start, 0, 10], [start + 1, 0, 11]], dtype=dtype)
    holes = np.array([[start, 0, start + 1, 1], [0, 2, 1, 3]], dtype=np.int64)
    if transpose:
        points[:, :2] = points[:, 1::-1]
        holes = holes[:, [1, 0, 3, 2]]

    for rows in (points[:1], points[1:], points, np.tile(points, (6, 1))):
        for rectangles in (holes[:1], holes):
            result = fdropout.filter_keypoints_in_holes(rows, rectangles)
            np.testing.assert_array_equal(result, rows[rows[:, 2] == 11], strict=True)


@pytest.mark.parametrize(("center", "dtype"), [(2**53, np.int64), (-(2**53 + 4), np.int64), (2**63, np.uint64)])
@pytest.mark.parametrize("transpose", [False, True])
def test_dropout_visibility_inexact_integer_edges(center: int, dtype: type[np.generic], transpose: bool) -> None:
    # The shared edge center + 1 rounds down to center in float64. The two rows use opposite sides of it.
    neighbor = np.nextafter(np.float64(center), np.inf)
    points = np.array([[center, 0, 0], [neighbor, 0, 1], [center, 1, 2], [neighbor, 1, 3], [0, 2, 4], [0.5, 2, 5]])
    holes = np.array([[center, 0, center + 1, 1], [center + 1, 1, int(neighbor) + 1, 2], [0, 2, 1, 3]], dtype=dtype)
    if transpose:
        points = points[:, [1, 0, 2]]
        holes = holes[:, [1, 0, 3, 2]]
    points = np.tile(points, (6, 1))
    points.flags.writeable = holes.flags.writeable = False

    for rectangles, visible in ((holes[:1], [1, 2, 3, 4, 5]), (holes[1:2], [0, 1, 2, 4, 5]), (holes, [1, 2, 5])):
        for rows in (points[:31], points[:32]):
            result = fdropout.filter_keypoints_in_holes(rows, rectangles)
            np.testing.assert_array_equal(result, rows[np.isin(rows[:, 2], visible)], strict=True)
            assert not np.shares_memory(result, rows)


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="Requires half pixels beyond float64 precision")
def test_dropout_visibility_extended_precision_literal_edge() -> None:
    center = 2**52
    tie = np.longdouble(center) + np.longdouble(0.5)
    points = np.tile(np.array([[center, 0], [tie, 0]], dtype=np.longdouble), (16, 1))
    holes = np.array([[center, 0, center + 1, 1], [0, 1, 1, 2]], dtype=np.int64)
    for rectangles in (holes[:1], holes):
        result = fdropout.filter_keypoints_in_holes(points, rectangles)
        np.testing.assert_array_equal(result, points[1::2], strict=True)


@pytest.mark.parametrize(
    ("width", "stop", "survivors"),
    [
        (2**23, 2**23, [2, 3]),
        (2**23 + 1, 2**23, [1, 2, 3]),
        (2**23 + 1, 2**23 + 1, [0, 3]),
        (2**23 + 2, 2**23 + 1, [0, 3]),
    ],
)
def test_dropout_visibility_float32_edges(width: int, stop: int, survivors: list[int]) -> None:
    # At the next pixel after 2**23, the upper half-pixel edge no longer fits in float32.
    limit = 2**23
    points = np.zeros((2048, 3), dtype=np.float32)
    points[:, 0] = np.tile([limit - 1, limit - 0.5, limit, limit + 1], 512)
    points[:, 2] = np.tile(np.arange(4), 512)
    holes = np.array([[stop - 1, 0, stop, 1], [width, 0, width, 1]], dtype=np.int32)
    expected = points[np.isin(points[:, 2], survivors)]
    for rectangles in (holes[:1], holes, np.tile(holes, (5, 1))):
        result = fdropout._filter_keypoints_in_holes(points, rectangles, shape=(1, width))
        np.testing.assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize(("num_holes", "num_points"), [(256, 1024), (257, 1024), (1024, 257), (513, 1024)])
def test_dropout_visibility_slice_union_removes_first_and_last_hits(num_holes: int, num_points: int) -> None:
    # Cross the two-axis comparison limit, reverse the broadcast, then put the last hit in a second block.
    holes = np.tile(np.array([[0, 0, 1, 1]], dtype=np.int32), (num_holes, 1))
    holes[-1] = [1, 1, 2, 2]
    labels = np.arange(num_points)
    points = np.column_stack((labels % 2, labels // 2, labels)).astype(np.float32, order="F")
    points.flags.writeable = holes.flags.writeable = False
    # (1, 0) and (0, 1) must survive even though each coordinate matches a different hole.
    expected = np.delete(points, [0, 3], axis=0)
    for result in (
        fdropout.filter_keypoints_in_holes(points, holes),
        fdropout._filter_keypoints_in_holes(points, holes, shape=((num_points + 1) // 2, 2)),
    ):
        np.testing.assert_array_equal(result, expected, strict=True)
        assert not np.shares_memory(result, points)
