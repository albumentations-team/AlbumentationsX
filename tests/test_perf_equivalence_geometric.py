import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.core.bbox_utils import bboxes_from_masks, masks_from_bboxes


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

    result = A.LetterBox(size=size, interpolation=interpolation, fill=3.0, p=1)(image=image)["image"]

    pad_top = (size[0] - 20) // 2
    expected = np.full((*size, 3), 3.0, dtype=np.float32)
    expected[pad_top : pad_top + 20] = -2.0
    np.testing.assert_array_equal(result, expected)
