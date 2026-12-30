import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.augmentations.geometric._functional_distortion import (
    _spline_parameters_for_coordinates,
    evaluate_control_grid,
)
from albumentations.augmentations.geometric._functional_images import is_identity_matrix
from albumentations.augmentations.geometric._functional_keypoints import _refine_remapped_keypoints
from albumentations.core import bbox_utils
from albumentations.core.bbox_utils import (
    bboxes_from_masks,
    mask_to_bboxes,
    masks_from_bboxes,
    obb_to_polygons,
)
from albumentations.core.transform_params import SampledParams


@pytest.mark.parametrize("bbox_type", ["hbb", "obb"])
@pytest.mark.parametrize("num_boxes", [1, 2, 3])
def test_remap_bboxes_does_not_depend_on_box_count(bbox_type: str, num_boxes: int) -> None:
    height, width = 32, 48
    map_x, map_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x += 0.5
    map_y -= 0.5
    box = [5.0, 6.0, 21.0, 17.0] if bbox_type == "hbb" else [5.0, 6.0, 21.0, 17.0, 20.0]
    many = np.tile(np.array(box, dtype=np.float32), (3, 1))
    expected = fgeometric.remap_bboxes(many, map_x, map_y, (height, width), bbox_type)[:num_boxes]

    result = fgeometric.remap_bboxes(many[:num_boxes], map_x, map_y, (height, width), bbox_type)

    np.testing.assert_array_equal(result, expected)


def _reference_distorted_boxes(bboxes: np.ndarray, mesh: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    result = bboxes.copy()
    masks = masks_from_bboxes(bboxes, shape)
    result[:, :4] = bboxes_from_masks(np.stack([fgeometric.distort_image(m, mesh, cv2.INTER_NEAREST) for m in masks]))
    return result


def _elastic_mesh(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    tiles = fgeometric.split_uniform_grid(shape, (4, 3), rng)
    cells = np.array([[left, top, right, bottom] for top, left, bottom, right in tiles]).reshape(4, 3, 4)
    return np.hstack((cells.reshape(-1, 4), fgeometric.generate_distorted_grid_polygons(cells, 9, rng)))


def _random_boxes(num_boxes: int, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    height, width = shape
    x = np.sort(rng.uniform(-3, width + 3, (num_boxes, 2)), axis=1)
    y = np.sort(rng.uniform(-3, height + 3, (num_boxes, 2)), axis=1)
    return np.column_stack((x[:, 0], y[:, 0], x[:, 1], y[:, 1], np.arange(num_boxes))).astype(np.float32)


@pytest.mark.parametrize("num_boxes", [1, 7, 128])
def test_bbox_distort_image_matches_per_box_masks(num_boxes: int) -> None:
    shape = (67, 93)
    rng = np.random.default_rng(num_boxes)
    mesh = _elastic_mesh(shape, rng)
    bboxes = _random_boxes(num_boxes, shape, rng)

    result = fgeometric.bbox_distort_image(bboxes, mesh, shape)

    expected = _reference_distorted_boxes(bboxes, mesh, shape)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def test_bbox_distort_image_accepts_more_boxes_than_opencv_channels() -> None:
    shape = (67, 93)
    rng = np.random.default_rng(0)
    mesh = _elastic_mesh(shape, rng)
    bboxes = _random_boxes(600, shape, rng)

    result = fgeometric.bbox_distort_image(bboxes, mesh, shape)

    np.testing.assert_array_equal(result, _reference_distorted_boxes(bboxes, mesh, shape))


@pytest.mark.parametrize("interpolation", [cv2.INTER_CUBIC, cv2.INTER_LANCZOS4])
@pytest.mark.parametrize("size", [(20, 30), (30, 30)])
def test_letterbox_without_resampling_keeps_float_values_and_fill(size: tuple[int, int], interpolation: int) -> None:
    image = np.full((20, 30, 3), -2.0, dtype=np.float32)

    transform = A.Compose([A.LetterBox(size=size, interpolation=interpolation, fill=3.0, p=1)])

    result = transform(image=image)["image"]

    pad_top = (size[0] - 20) // 2
    expected = np.full((*size, 3), 3.0, dtype=np.float32)
    expected[pad_top : pad_top + 20] = -2.0
    np.testing.assert_array_equal(result, expected)


def _maps(shape: tuple[int, int], kind: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    map_x, map_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    if kind == "half_pixel":
        return map_x + 0.5, map_y - 0.5
    if kind == "far":
        return width - 1 - map_x, height - 1 - map_y
    if kind == "non_finite":
        map_x[3:9, 4:20] = np.nan
        map_y[10:14, 30:50] = np.inf
        return map_x + 2, map_y - 1
    noise_x, noise_y = rng.uniform(-6, 6, (2, *shape)).astype(np.float32)
    return map_x + noise_x, map_y + noise_y


def _reference_remapped_boxes(
    bboxes: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    shape: tuple[int, int],
    bbox_type: str,
) -> np.ndarray:
    height, width = shape
    masks = []
    bounds = []
    for box in bboxes:
        mask = np.zeros(shape, dtype=np.uint8)
        if bbox_type == "obb":
            cv2.fillConvexPoly(mask, np.rint(obb_to_polygons(box[None])[0]).astype(np.int32), 1)
        else:
            left, top, right, bottom = (
                min(limit, max(0, round(float(value))))
                for value, limit in zip(box[:4], (width, height, width, height), strict=True)
            )
            mask[top:bottom, left:right] = 1
        # Three channels: the rounding the box-count independent fix standardizes on.
        warped = cv2.remap(cv2.merge((mask, mask, mask)), map_x, map_y, cv2.INTER_NEAREST)[..., 0]
        if bbox_type == "obb":
            masks.append(warped)
        else:
            ys, xs = np.nonzero(warped)
            bounds.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if xs.size else box[:4].tolist())
    if bbox_type == "obb":
        return mask_to_bboxes(np.stack(masks, axis=-1), bboxes, bbox_type="obb")
    return np.column_stack((bounds, bboxes[:, 4:])) if bboxes.shape[1] > 4 else np.array(bounds)


@pytest.mark.parametrize("normalized", [False, True])
def test_remap_bboxes_half_open_support(normalized: bool) -> None:
    shape = (8, 16)
    map_x, map_y = np.full((2, *shape), -1, dtype=np.float32)
    # The last two samples lie exactly on the first box's excluded right and bottom edges.
    for x, y, source_x, source_y in [(5, 3, 2, 2), (7, 4, 3, 3), (11, 4, 4, 3), (7, 6, 3, 4)]:
        map_x[y, x], map_y[y, x] = source_x, source_y
    pixels = np.array([[2, 2, 4, 4, 11], [2, 2, 4, 4, 12], [3, 2, 5, 4, 13]], dtype=np.float32)
    expected = _reference_remapped_boxes(pixels, map_x, map_y, shape, "hbb")
    np.testing.assert_array_equal(expected, [[5, 3, 8, 5, 11], [5, 3, 8, 5, 12], [7, 4, 12, 5, 13]])

    storage = np.zeros((3, 10), dtype=np.float32)
    boxes = storage[:, ::2]
    scale = np.array([16, 8, 16, 8, 1]) if normalized else 1
    boxes[:] = pixels / scale
    boxes.flags.writeable = False
    original = storage.copy(), map_x.copy(), map_y.copy()
    result = fgeometric.remap_bboxes(boxes, map_x, map_y, shape, "hbb", normalized=normalized)
    np.testing.assert_array_equal(result, expected / scale)
    result[:] = -1
    for source, before in zip((storage, map_x, map_y), original, strict=True):
        np.testing.assert_array_equal(source, before)
    again = fgeometric.remap_bboxes(boxes, map_x, map_y, shape, "hbb", normalized=normalized)
    np.testing.assert_array_equal(again, expected / scale)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_remap_bboxes_fractional_and_empty(dtype: type[np.floating]) -> None:
    shape = (8, 16)
    map_y, map_x = np.indices(shape, dtype=np.float32)
    boxes = np.array([[2.5, 1.5, 5.5, 4.5, 11], [10, 4, 11, 5, 12]], dtype=dtype)
    moved = fgeometric.remap_bboxes(boxes, map_x - 1, map_y - 1, shape, "hbb")
    np.testing.assert_array_equal(moved, [[3, 3, 7, 5, 11], [11, 5, 12, 6, 12]])

    # Only the first box has in-frame pixels. The others retain their original edges and IDs.
    clipped = np.array(
        [
            [-2, 1, 2, 4, 10],
            [-3, 1, 0, 4, 11],
            [16, 1, 18, 4, 12],
            [1, -3, 4, 0, 13],
            [1, 8, 4, 10, 14],
            [5.125, 2, 5.375, 4, 15],
        ],
        dtype=dtype,
    )
    expected = clipped.copy()
    expected[0, 0] = 0
    np.testing.assert_array_equal(fgeometric.remap_bboxes(clipped, map_x, map_y, shape, "hbb"), expected)
    np.testing.assert_array_equal(fgeometric.remap_bboxes(clipped[-1:], map_x, map_y, shape, "hbb"), clipped[-1:])
    missing = np.full(shape, -1, dtype=np.float32)
    np.testing.assert_array_equal(fgeometric.remap_bboxes(boxes, missing, missing, shape, "hbb"), boxes)


@pytest.mark.parametrize("kind", ["half_pixel", "far", "noise", "non_finite"])
@pytest.mark.parametrize("bbox_type", ["hbb", "obb"])
@pytest.mark.parametrize("num_boxes", [1, 2, 5, 131])
def test_remap_bboxes_matches_reference(kind: str, bbox_type: str, num_boxes: int) -> None:
    shape = (41, 59)
    rng = np.random.default_rng(num_boxes)
    map_x, map_y = _maps(shape, kind, rng)
    bboxes = _random_boxes(num_boxes, shape, rng)
    if bbox_type == "obb":
        bboxes = np.column_stack((bboxes[:, :4], rng.uniform(-90, 90, num_boxes), bboxes[:, 4:])).astype(np.float32)

    result = fgeometric.remap_bboxes(bboxes, map_x, map_y, shape, bbox_type)

    expected = _reference_remapped_boxes(bboxes, map_x, map_y, shape, bbox_type)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def _reference_shuffled_boxes(
    bboxes: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
    shape: tuple[int, int],
    min_area: float,
    min_visibility: float,
) -> np.ndarray:
    components_masks, extras = [], []
    for index, mask in enumerate(masks_from_bboxes(bboxes, shape)):
        num_components, components = cv2.connectedComponents(fgeometric.swap_tiles_on_image(mask, tiles, mapping))
        for label in range(1, num_components):
            component = (components == label).astype(np.uint8)
            area = float(component.sum())
            if area >= min_area and area / float(mask.sum()) >= min_visibility:
                components_masks.append(component)
                extras.append(bboxes[index, 4:])
    if not components_masks:
        return np.zeros((0, bboxes.shape[1]), dtype=bboxes.dtype)
    return np.column_stack([bboxes_from_masks(np.array(components_masks)), np.array(extras)])


@pytest.mark.parametrize(("min_area", "min_visibility"), [(0, 0), (30, 0.25), (1e9, 0)])
@pytest.mark.parametrize("grid", [(2, 2), (5, 4), (9, 7)])
def test_bboxes_grid_shuffle_matches_reference(grid: tuple[int, int], min_area: float, min_visibility: float) -> None:
    shape = (47, 63)
    rng = np.random.default_rng(grid[0])
    tiles = fgeometric.split_uniform_grid(shape, grid, rng)
    mapping = fgeometric.shuffle_tiles_within_shape_groups(fgeometric.create_shape_groups(tiles), rng)
    bboxes = _random_boxes(40, shape, rng)

    result = fgeometric.bboxes_grid_shuffle(bboxes, tiles, mapping, shape, min_area, min_visibility, "hbb")

    expected = _reference_shuffled_boxes(bboxes, tiles, mapping, shape, min_area, min_visibility)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("operation", ["dilation", "erosion"])
@pytest.mark.parametrize("kernel_size", [1, 2, 5, 12, 80])
def test_bboxes_morphology_matches_reference(operation: str, kernel_size: int) -> None:
    shape = (47, 63)
    rng = np.random.default_rng(kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    bboxes = _random_boxes(40, shape, rng)
    bboxes[0, :4] = 0, 0, 63, 47

    result = fgeometric.bboxes_morphology(bboxes, kernel, operation, shape, "hbb")

    masks = masks_from_bboxes(bboxes, shape)
    expected = bboxes.copy()
    expected[:, :4] = bboxes_from_masks(np.stack([fgeometric.morphology(m, kernel, operation) for m in masks]))
    np.testing.assert_array_equal(result, expected)


def _reference_keypoints_via_mask(
    keypoints: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=np.int16)
    for label, keypoint in enumerate(keypoints, start=1):
        if -0.5 <= keypoint[0] <= width - 0.5 and -0.5 <= keypoint[1] <= height - 0.5:
            center = min(max(round(keypoint[0]), 0), width - 1), min(max(round(keypoint[1]), 0), height - 1)
            cv2.circle(mask, center, 1, label, -1)
    moved = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST)
    points = []
    for label, keypoint in enumerate(keypoints, start=1):
        target_y, target_x = np.nonzero(moved == label)
        if target_x.size:
            source_y, source_x = np.nonzero(mask == label)
            x = target_x.sum() / target_x.size + keypoint[0] - source_x.sum() / source_x.size
            y = target_y.sum() / target_y.size + keypoint[1] - source_y.sum() / source_y.size
            points.append(np.concatenate([[x, y], keypoint[2:]]))
    return np.array(points) if points else np.zeros((0, keypoints.shape[1]))


def _random_keypoints(num: int, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    keypoints = rng.uniform(0, 1, (num, 6))
    keypoints[:, 0] = keypoints[:, 0] * (shape[1] + 4) - 2
    keypoints[:, 1] = keypoints[:, 1] * (shape[0] + 4) - 2
    return keypoints.astype(np.float32)


@pytest.mark.parametrize("kind", ["half_pixel", "far", "noise"])
@pytest.mark.parametrize("num_keypoints", [1, 60])
def test_remap_keypoints_via_mask_matches_reference(kind: str, num_keypoints: int) -> None:
    shape = (41, 59)
    rng = np.random.default_rng(num_keypoints)
    map_x, map_y = _maps(shape, kind, rng)
    keypoints = _random_keypoints(num_keypoints, shape, rng)

    result = fgeometric.remap_keypoints_via_mask(keypoints, map_x, map_y, shape)

    expected = _reference_keypoints_via_mask(keypoints, map_x, map_y, shape)
    if len(expected):
        # The reference stops at whole-pixel accuracy. The subpixel refinement runs on top of it.
        sources = keypoints[np.isin(keypoints[:, 2], expected[:, 2].astype(np.float32))]
        expected[:, :2], _ = _refine_remapped_keypoints(expected[:, :2], sources[:, :2], map_x, map_y)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("scale_x", [0.37, np.float64(1.7), 3])
def test_keypoints_scale_matches_reference(dtype: type[np.generic], scale_x: float) -> None:
    keypoints = (_random_keypoints(20, (41, 59), np.random.default_rng(0)) * 3).astype(dtype)
    x, y, z, angle, scale = keypoints[:, :5].T
    scaled = [(x + 0.5) * scale_x - 0.5, (y + 0.5) * 2.5 - 0.5, z, angle, scale * max(scale_x, 2.5)]

    result = fgeometric.keypoints_scale(keypoints, scale_x, 2.5)

    expected = np.column_stack([np.column_stack(scaled), keypoints[:, 5:]])
    assert result.dtype == expected.dtype
    assert result.flags.c_contiguous
    assert not np.shares_memory(result, keypoints)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("num_points", [0, 1, 200])
def test_evaluate_control_grid_matches_reference(num_points: int) -> None:
    shape = (41, 59)
    rng = np.random.default_rng(num_points)
    points = rng.uniform(-5, 70, (num_points, 2))
    control = rng.uniform(-9, 9, (7, 6, 2))
    rows, row_weights = _spline_parameters_for_coordinates(points[:, 1], shape[0], 7)
    columns, column_weights = _spline_parameters_for_coordinates(points[:, 0], shape[1], 6)
    expected = np.zeros((num_points, 2))
    for i in range(4):
        for j in range(4):
            expected += control[rows[:, i], columns[:, j]] * row_weights[:, i, None] * column_weights[:, j, None]

    np.testing.assert_array_equal(evaluate_control_grid(points, control, shape), expected)


@pytest.mark.parametrize("last_row", [(0, 0, 1), (1e-3, -2e-3, 1), (0, 0, 2), (0, 0, 0)])
def test_apply_affine_to_points_matches_reference(last_row: tuple[float, float, float]) -> None:
    rng = np.random.default_rng(0)
    points = rng.uniform(-100, 100, (50, 2)).astype(np.float32)
    matrix = np.vstack((rng.uniform(-3, 3, (2, 3)), last_row))
    transformed = np.column_stack([points, np.ones(50)]) @ matrix.T
    eps = np.finfo(np.float64).eps
    w = np.where(np.abs(transformed[:, 2]) < eps, np.copysign(eps, transformed[:, 2]), transformed[:, 2])

    np.testing.assert_array_equal(fgeometric.apply_affine_to_points(points, matrix), transformed[:, :2] / w[:, None])


def test_apply_affine_to_points_accepts_2x3_matrix() -> None:
    points = np.array([[1.0, 2.0], [-3.0, 4.0]])
    matrix = np.array([[2.0, 0.0, 5.0], [1.0, 3.0, -1.0]])

    np.testing.assert_array_equal(fgeometric.apply_affine_to_points(points, matrix), [[7.0, 6.0], [-1.0, 8.0]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("offset", [0.0, 9e-9, 1.1e-8, 9e-6, 1.1e-5, np.nan, np.inf])
def test_is_identity_matrix_matches_allclose(dtype: type[np.floating], offset: float) -> None:
    for position in np.ndindex(3, 3):
        matrix = np.eye(3, dtype=dtype)
        matrix[position] += offset

        assert is_identity_matrix(matrix) == np.allclose(matrix, np.eye(3, dtype=dtype))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [0, 1, 3, 130])
def test_zero_padding_returns_contiguous_pixels(dtype: type[np.generic], channels: int) -> None:
    image = np.arange(8 * 9 * channels).reshape(8, 9, channels).astype(dtype)

    assert fgeometric.pad_with_params(image, 0, 0, 0, 0, cv2.BORDER_CONSTANT, 0) is image

    view = image[1:5, 2:7]
    result = fgeometric.pad_with_params(view, 0, 0, 0, 0, cv2.BORDER_REFLECT_101, None)
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result, view)


@pytest.mark.parametrize(
    "padding",
    [
        A.Pad(padding=0, p=1),
        A.PadIfNeeded(min_height=32, min_width=32, p=1),
        A.LetterBox(size=(32, 32), p=1),
        A.RandomCrop(height=32, width=32, pad_if_needed=True, p=1),
    ],
    ids=lambda transform: type(transform).__name__,
)
@pytest.mark.parametrize(
    "dropout",
    [
        A.CoarseDropout(num_holes_range=(4, 4), fill=7, fill_mask=3, p=1),
        A.ChannelDropout(p=1),
        A.PixelDropout(dropout_prob=0.5, mask_drop_value=3, p=1),
        A.MaskDropout(max_objects_range=(1, 1), p=1),
    ],
    ids=lambda transform: type(transform).__name__,
)
def test_dropout_after_zero_padding_keeps_the_input(padding: A.BasicTransform, dropout: A.BasicTransform) -> None:
    image = np.full((32, 32, 3), 100, dtype=np.uint8)
    mask = np.ones((32, 32, 1), dtype=np.uint8)
    original_image, original_mask = image.copy(), mask.copy()

    result = A.Compose([padding, dropout], seed=0)(image=image, mask=mask)

    assert not np.array_equal(result["image"], original_image)
    np.testing.assert_array_equal(image, original_image)
    np.testing.assert_array_equal(mask, original_mask)


@pytest.mark.parametrize("bbox_type", ["hbb", "obb"])
def test_empty_annotations_keep_their_shape(bbox_type: str) -> None:
    shape = (41, 59)
    bboxes = np.zeros((0, 6), dtype=np.float32)
    keypoints = np.zeros((0, 6), dtype=np.float32)
    map_x, map_y = _maps(shape, "noise", np.random.default_rng(0))

    assert fgeometric.remap_bboxes(bboxes, map_x, map_y, shape, bbox_type).shape == (0, 6)
    assert fgeometric.keypoints_scale(keypoints, 2, 2).shape == (0, 6)
    assert fgeometric.remap_keypoints_via_mask(keypoints, map_x, map_y, shape).shape == (0, 6)


@pytest.mark.parametrize(("height", "width"), [(30, 200), (200, 30)])
def test_remap_bboxes_with_maps_smaller_than_the_image(height: int, width: int) -> None:
    shape = (height, width)
    map_x, map_y = _maps((20, 20), "noise", np.random.default_rng(0))
    map_x += width - 25
    map_y += height - 25
    bboxes = _random_boxes(9, shape, np.random.default_rng(1))

    result = fgeometric.remap_bboxes(bboxes, map_x, map_y, shape, "hbb")

    np.testing.assert_array_equal(result, _reference_remapped_boxes(bboxes, map_x, map_y, shape, "hbb"))


@pytest.mark.parametrize(
    ("transform", "spatial_shape"),
    [
        (A.Transpose(p=1), (12, 10)),
        (A.D4(p=1), None),
        (A.CenterCrop(height=4, width=6, p=1), (4, 6)),
        (A.CenterCrop(height=16, width=18, pad_if_needed=True, p=1), (16, 18)),
    ],
)
def test_zero_channel_mask_batches_keep_their_length(
    transform: A.BasicTransform,
    spatial_shape: tuple[int, int] | None,
) -> None:
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    masks = np.zeros((2, 10, 12, 0), dtype=np.uint8)

    result = A.Compose([transform], seed=0)(image=image, masks=masks)

    assert result["masks"].shape == (2, *(spatial_shape or result["image"].shape[:2]), 0)


@pytest.mark.parametrize("name", ["bboxes_from_masks", "bboxes_to_mask", "mask_to_bboxes", "masks_from_bboxes"])
def test_geometric_functional_keeps_bbox_mask_helpers(name: str) -> None:
    assert getattr(fgeometric, name) is getattr(bbox_utils, name)


@pytest.mark.parametrize(
    "transform",
    [A.CenterCrop(height=4, width=6, p=1), A.CenterCrop(height=16, width=18, pad_if_needed=True, p=1)],
)
def test_crop_of_masks_without_pixels_returns_background(transform: A.BasicTransform) -> None:
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    # NumPy reuses small freed blocks, so an uninitialized output would show these ones.
    for shape in ((2, 4, 6, 1), (2, 16, 18, 1)):
        np.ones(shape, dtype=np.uint8)

    result = A.Compose([transform])(image=image, masks=np.zeros((2, 0, 12, 1), dtype=np.uint8))["masks"]

    assert result.shape == (2, transform.height, transform.width, 1)
    assert not result.any()


def _bboxes_from_masks_reference(masks: np.ndarray) -> np.ndarray:
    """Per-mask scan of the occupied rows and columns, as `bboxes_from_masks` did before the argmax form."""
    if masks.ndim == 2:
        masks = masks[np.newaxis, ...]
    rows = np.any(masks, axis=-1)
    cols = np.any(masks, axis=1)
    bboxes = np.zeros((masks.shape[0], 4), dtype=np.int32)
    for i, (row, col) in enumerate(zip(rows, cols, strict=True)):
        if not np.any(row) or not np.any(col):
            bboxes[i] = [-1, -1, -1, -1]
        else:
            y_min, y_max = np.where(row)[0][[0, -1]]
            x_min, x_max = np.where(col)[0][[0, -1]]
            bboxes[i] = [x_min, y_min, x_max + 1, y_max + 1]
    return bboxes


@pytest.mark.parametrize(
    "shape", [(1, 5, 7), (10, 40, 50), (3, 1, 9), (4, 9, 1), (2, 1, 1), (1, 0, 8), (2, 6, 0), (3, 0, 0), (0, 4, 4)]
)
@pytest.mark.parametrize("density", [0.0, 0.001, 0.05, 0.5, 1.0])
@pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.float32])
def test_bboxes_from_masks_matches_the_per_mask_scan(shape: tuple[int, ...], density: float, dtype: type) -> None:
    masks = (np.random.default_rng(sum(shape)).random(shape) < density).astype(dtype)

    result = bboxes_from_masks(masks)

    np.testing.assert_array_equal(result, _bboxes_from_masks_reference(masks), strict=True)
    assert result.dtype == np.int32


def test_bboxes_from_masks_accepts_a_single_mask() -> None:
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[2:4, 3:7] = 1

    np.testing.assert_array_equal(bboxes_from_masks(mask), np.array([[3, 2, 7, 4]], dtype=np.int32), strict=True)
    np.testing.assert_array_equal(
        bboxes_from_masks(np.zeros((6, 8), dtype=np.uint8)), np.array([[-1, -1, -1, -1]], dtype=np.int32), strict=True
    )


@pytest.mark.parametrize("num_boxes", [1, 3, 4, 40])
@pytest.mark.parametrize("magnitude", [3, 24], ids=["convex", "folded"])
def test_bbox_distort_image_matches_warped_box_masks(num_boxes: int, magnitude: int) -> None:
    shape = (96, 96)
    image = np.zeros(shape, dtype=np.uint8)
    rng = np.random.default_rng(137)
    pipeline = A.ReplayCompose([A.GridElasticDeform((6, 6), magnitude, p=1)], seed=137)

    for _ in range(10):
        replay = pipeline(image=image)["replay"]
        mesh = SampledParams.from_dict(replay["transforms"][0]["params"]).params_for("image")["generated_mesh"]
        corners = rng.integers(0, 80, (num_boxes, 2))
        boxes = np.hstack((corners, corners + rng.integers(0, 17, (num_boxes, 2)))).astype(np.float32)
        expected = np.full_like(boxes, -1)
        for index, (x_min, y_min, x_max, y_max) in enumerate(boxes.astype(int)):
            mask = np.zeros(shape, dtype=np.uint8)
            mask[y_min:y_max, x_min:x_max] = 1
            x, y, width, height = cv2.boundingRect(fgeometric.distort_image(mask, mesh, cv2.INTER_NEAREST))
            if width:
                expected[index] = (x, y, x + width, y + height)

        np.testing.assert_array_equal(fgeometric.bbox_distort_image(boxes, mesh, shape), expected)
