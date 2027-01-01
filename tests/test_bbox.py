from collections.abc import Callable

import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations import RandomCrop, RandomResizedCrop, RandomSizedCrop, Rotate
from albumentations.augmentations.crops.functional import crop_bboxes_by_coords
from albumentations.augmentations.dropout.functional import resize_boxes_to_visible_area
from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.augmentations.geometric.functional import bboxes_grid_shuffle
from albumentations.core.bbox_utils import (
    BboxProcessor,
    bboxes_from_masks,
    bboxes_to_mask,
    calculate_bbox_areas_in_pixels,
    check_bboxes,
    clip_bboxes_geometry,
    convert_bboxes_from_albumentations,
    convert_bboxes_to_albumentations,
    denormalize_bboxes,
    filter_bboxes,
    filter_bboxes_with_mask,
    mask_to_bboxes,
    masks_from_bboxes,
    normalize_bboxes,
    obb_to_polygons,
    polygons_to_obb,
    union_of_bboxes,
)
from albumentations.core.composition import BboxParams, Compose, ReplayCompose
from albumentations.core.transforms_interface import BasicTransform, NoOp
from tests.helpers import obb_corners_equivalent, polygon_area, polygon_center


def _sort_polygon(poly: np.ndarray) -> np.ndarray:
    center = polygon_center(poly)
    angles = np.arctan2(poly[:, 1] - center[1], poly[:, 0] - center[0])
    order = np.argsort(angles)
    return poly[order]


@pytest.mark.parametrize(
    "bboxes, image_shape, expected",
    [
        (
            np.array([[10, 20, 30, 40], [50, 60, 70, 80]]),
            (100, 200),
            np.array([[0.05, 0.2, 0.15, 0.4], [0.25, 0.6, 0.35, 0.8]]),
        ),
        (
            np.array([[0, 0, 200, 100]]),
            (100, 200),
            np.array([[0, 0, 1, 1]]),
        ),
        (
            np.array([[50, 50, 150, 150, 1], [25, 25, 75, 75, 2]]),
            (200, 200),
            np.array([[0.25, 0.25, 0.75, 0.75, 1], [0.125, 0.125, 0.375, 0.375, 2]]),
        ),
        (
            np.array([]),
            (100, 100),
            np.array([]),
        ),
    ],
)
def test_normalize_bboxes(bboxes, image_shape, expected):
    result = normalize_bboxes(bboxes, image_shape)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_normalize_bboxes_preserves_input():
    bboxes = np.array([[10, 20, 30, 40], [50, 60, 70, 80]])
    image_shape = (100, 200)
    original_bboxes = bboxes.copy()

    normalize_bboxes(bboxes, image_shape)

    np.testing.assert_array_equal(bboxes, original_bboxes)


def test_normalize_bboxes_output_type():
    bboxes = np.array([[10, 20, 30, 40], [50, 60, 70, 80]])
    image_shape = (100, 200)

    result = normalize_bboxes(bboxes, image_shape)

    assert isinstance(result, np.ndarray)
    assert result.dtype == float


@pytest.mark.parametrize(
    "bboxes, image_shape, expected",
    [
        (
            np.array([[0.05, 0.2, 0.15, 0.4], [0.25, 0.6, 0.35, 0.8]]),
            (100, 200),
            np.array([[10, 20, 30, 40], [50, 60, 70, 80]]),
        ),
        (
            np.array([[0, 0, 1, 1]]),
            (100, 200),
            np.array([[0, 0, 200, 100]]),
        ),
        (
            np.array([[0.25, 0.25, 0.75, 0.75, 1], [0.125, 0.125, 0.375, 0.375, 2]]),
            (200, 200),
            np.array([[50, 50, 150, 150, 1], [25, 25, 75, 75, 2]]),
        ),
        (
            np.array([]),
            (100, 100),
            np.array([]),
        ),
    ],
)
def test_denormalize_bboxes(bboxes, image_shape, expected):
    result = denormalize_bboxes(bboxes, image_shape)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_denormalize_bboxes_preserves_input():
    bboxes = np.array([[0.05, 0.2, 0.15, 0.4], [0.25, 0.6, 0.35, 0.8]])
    image_shape = (100, 200)
    original_bboxes = bboxes.copy()

    denormalize_bboxes(bboxes, image_shape)

    np.testing.assert_array_equal(bboxes, original_bboxes)


def test_denormalize_bboxes_output_type():
    bboxes = np.array([[0.05, 0.2, 0.15, 0.4], [0.25, 0.6, 0.35, 0.8]])
    image_shape = (100, 200)

    result = denormalize_bboxes(bboxes, image_shape)

    assert isinstance(result, np.ndarray)
    assert result.dtype == float


@pytest.mark.parametrize(
    "bboxes, image_shape",
    [
        (np.array([[10, 20, 30, 40], [50, 60, 70, 80]]), (100, 200)),
        (np.array([[0, 0, 200, 100]]), (100, 200)),
        (np.array([[50, 50, 150, 150, 1], [25, 25, 75, 75, 2]]), (200, 200)),
        (np.array([]), (100, 100)),
    ],
)
def test_normalize_denormalize_roundtrip(bboxes, image_shape):
    normalized = normalize_bboxes(bboxes, image_shape)
    denormalized = denormalize_bboxes(normalized, image_shape)
    np.testing.assert_allclose(denormalized, bboxes, rtol=1e-5)


@pytest.mark.parametrize(
    "bboxes, image_shape",
    [
        (np.array([[0.05, 0.2, 0.15, 0.4], [0.25, 0.6, 0.35, 0.8]]), (100, 200)),
        (np.array([[0, 0, 1, 1]]), (100, 200)),
        (np.array([[0.25, 0.25, 0.75, 0.75, 1], [0.125, 0.125, 0.375, 0.375, 2]]), (200, 200)),
        (np.array([]), (100, 100)),
    ],
)
def test_denormalize_normalize_roundtrip(bboxes, image_shape):
    denormalized = denormalize_bboxes(bboxes, image_shape)
    normalized = normalize_bboxes(denormalized, image_shape)
    np.testing.assert_allclose(normalized, bboxes, rtol=1e-5)


@pytest.mark.parametrize(
    "bboxes, image_shape, expected",
    [
        (
            np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.8, 0.8]]),
            (100, 100),
            np.array([1600, 3600]),
        ),
        (
            np.array([[0, 0, 1, 1]]),
            (200, 300),
            np.array([60000]),
        ),
        (
            np.array([[0.25, 0.25, 0.75, 0.75, 1], [0.1, 0.1, 0.9, 0.9, 2]]),
            (100, 100),
            np.array([2500, 6400]),
        ),
        (
            np.array([]),
            (100, 100),
            np.array([]),
        ),
        (
            np.array([[0.1, 0.1, 0.3, 0.3], [0.4, 0.4, 0.6, 0.6]]),
            (50, 200),
            np.array([400, 400]),
        ),
    ],
)
def test_calculate_bbox_areas(bboxes, image_shape, expected):
    result = calculate_bbox_areas_in_pixels(bboxes, image_shape)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_calculate_bbox_areas_preserves_input():
    bboxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.8, 0.8]])
    image_shape = (100, 100)
    original_bboxes = bboxes.copy()

    calculate_bbox_areas_in_pixels(bboxes, image_shape)

    np.testing.assert_array_equal(bboxes, original_bboxes)


def test_calculate_bbox_areas_output_type():
    bboxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.8, 0.8]])
    image_shape = (100, 100)

    result = calculate_bbox_areas_in_pixels(bboxes, image_shape)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64


def test_calculate_bbox_areas_zero_area():
    bboxes = np.array([[0.1, 0.1, 0.1, 0.2], [0.3, 0.3, 0.4, 0.3]])  # Zero width and zero height
    image_shape = (100, 100)
    result = calculate_bbox_areas_in_pixels(bboxes, image_shape)
    np.testing.assert_allclose(result, [0, 0], atol=1e-10)


@pytest.mark.parametrize(
    "bboxes, source_format, image_shape, expected",
    [
        # COCO format
        (
            np.array([[10, 20, 30, 40], [50, 60, 20, 30]]),
            "coco",
            (100, 200),
            np.array([[0.05, 0.2, 0.2, 0.6], [0.25, 0.6, 0.35, 0.9]]),
        ),
        # Pascal VOC format
        (
            np.array([[10, 20, 40, 60], [50, 60, 70, 90]]),
            "pascal_voc",
            (100, 200),
            np.array([[0.05, 0.2, 0.2, 0.6], [0.25, 0.6, 0.35, 0.9]]),
        ),
        # YOLO format
        (
            np.array([[0.25, 0.5, 0.2, 0.4], [0.7, 0.8, 0.2, 0.3]]),
            "yolo",
            (100, 200),  # image shape doesn't matter for YOLO
            np.array([[0.15, 0.3, 0.35, 0.7], [0.6, 0.65, 0.8, 0.95]]),
        ),
        # cxcywh format (center + wh in pixels)
        (
            np.array([[50, 50, 30, 40], [150, 75, 40, 40]]),
            "cxcywh",
            (100, 200),
            np.array([[0.175, 0.3, 0.325, 0.7], [0.65, 0.55, 0.85, 0.95]]),
        ),
        # With additional columns
        (
            np.array([[10, 20, 30, 40, 1], [50, 60, 20, 30, 2]]),
            "coco",
            (100, 200),
            np.array([[0.05, 0.2, 0.2, 0.6, 1], [0.25, 0.6, 0.35, 0.9, 2]]),
        ),
        # Empty array
        (
            np.array([]).reshape(0, 4),
            "coco",
            (100, 200),
            np.array([]).reshape(0, 4),
        ),
    ],
)
def test_convert_bboxes_to_albumentations(bboxes, source_format, image_shape, expected):
    bbox_type = "obb" if source_format == "cxcywh" and bboxes.shape[1] >= 5 else "hbb"
    result = convert_bboxes_to_albumentations(bboxes, source_format, image_shape, bbox_type)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_convert_bboxes_to_albumentations_preserves_input():
    bboxes = np.array([[10, 20, 30, 40], [50, 60, 20, 30]])
    original_bboxes = bboxes.copy()
    convert_bboxes_to_albumentations(bboxes, "coco", (100, 200), "hbb")
    np.testing.assert_array_equal(bboxes, original_bboxes)


def test_convert_bboxes_to_albumentations_output_type():
    bboxes = np.array([[10, 20, 30, 40], [50, 60, 20, 30]], dtype=np.float32)
    result = convert_bboxes_to_albumentations(bboxes, "coco", (100, 200), "hbb")
    assert isinstance(result, np.ndarray)
    assert result.dtype == bboxes.dtype


@pytest.mark.parametrize(
    "source_format, bboxes, image_shape, expected",
    [
        (
            "coco",
            np.array([[10, 20, 30, 40, 450.0]]),
            (100, 200),
            np.array([[0.05, 0.2, 0.2, 0.6, 450.0]]),
        ),
        (
            "pascal_voc",
            np.array([[10, 20, 40, 60, 450.0]]),
            (100, 200),
            np.array([[0.05, 0.2, 0.2, 0.6, 450.0]]),
        ),
        (
            "yolo",
            np.array([[0.25, 0.5, 0.2, 0.4, 450.0]]),
            (100, 200),
            np.array([[0.15, 0.3, 0.35, 0.7, 450.0]]),
        ),
        # cxcywh OBB: via boxPoints+polygons_to_obb. 30x40 at 90° -> width=40, height=30, angle=0°
        (
            "cxcywh",
            np.array([[50, 50, 30, 40, 450.0]]),
            (100, 200),
            np.array([[0.15, 0.35, 0.35, 0.65, 0.0]]),
        ),
    ],
)
def test_convert_bboxes_to_albumentations_preserves_obb_angle(source_format, bboxes, image_shape, expected):
    bbox_type = "obb" if source_format == "cxcywh" and bboxes.shape[1] >= 5 else "hbb"
    result = convert_bboxes_to_albumentations(bboxes, source_format, image_shape, bbox_type)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


@pytest.mark.parametrize("source_format", ["invalid_format", "COCO", "Pascal_VOC"])
def test_convert_bboxes_to_albumentations_invalid_format(source_format):
    bboxes = np.array([[10, 20, 30, 40]])
    with pytest.raises(ValueError, match="Unknown source_format"):
        convert_bboxes_to_albumentations(bboxes, source_format, (100, 200), "hbb")


def test_convert_bboxes_to_albumentations_yolo_invalid_range():
    bboxes = np.array([[0, 0.5, 0.2, 0.4], [1.1, 0.8, 0.2, 0.3]])
    with pytest.raises(ValueError, match="In YOLO format all coordinates must be float and in range"):
        convert_bboxes_to_albumentations(bboxes, "yolo", (100, 200), "hbb", check_validity=True)


@pytest.mark.parametrize("source_format", ["coco", "pascal_voc", "yolo", "cxcywh"])
def test_convert_bboxes_to_albumentations_check_validity(source_format, mocker):
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4]]) if source_format != "cxcywh" else np.array([[50, 50, 30, 40]])
    image_shape = (100, 200)
    mock_check_bboxes = mocker.patch("albumentations.core.bbox_utils.check_bboxes")

    convert_bboxes_to_albumentations(bboxes, source_format, image_shape, "hbb", check_validity=True)

    mock_check_bboxes.assert_called_once()


@pytest.mark.parametrize("source_format", ["coco", "pascal_voc", "cxcywh"])
def test_convert_bboxes_to_albumentations_calls_normalize(source_format, mocker):
    bboxes = np.array([[10, 20, 30, 40]]) if source_format != "cxcywh" else np.array([[50, 50, 30, 40]])
    image_shape = (100, 200)
    mock_normalize_bboxes = mocker.patch("albumentations.core.bbox_utils.normalize_bboxes", return_value=bboxes)

    convert_bboxes_to_albumentations(bboxes, source_format, image_shape, "hbb")

    mock_normalize_bboxes.assert_called_once()


def test_convert_bboxes_to_albumentations_yolo_does_not_call_normalize(mocker):
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4]])
    image_shape = (100, 200)
    mock_normalize_bboxes = mocker.patch("albumentations.core.bbox_utils.normalize_bboxes")

    convert_bboxes_to_albumentations(bboxes, "yolo", image_shape, "hbb")

    mock_normalize_bboxes.assert_not_called()


@pytest.mark.parametrize(
    "bboxes, target_format, image_shape, expected",
    [
        # Albumentations to COCO format
        (
            np.array([[0.05, 0.2, 0.2, 0.6], [0.25, 0.6, 0.35, 0.9]]),
            "coco",
            (100, 200),
            np.array([[10, 20, 30, 40], [50, 60, 20, 30]]),
        ),
        # Albumentations to Pascal VOC format
        (
            np.array([[0.05, 0.2, 0.2, 0.6], [0.25, 0.6, 0.35, 0.9]]),
            "pascal_voc",
            (100, 200),
            np.array([[10, 20, 40, 60], [50, 60, 70, 90]]),
        ),
        # Albumentations to YOLO format
        (
            np.array([[0.15, 0.3, 0.35, 0.7], [0.6, 0.65, 0.8, 0.95]]),
            "yolo",
            (100, 200),  # image shape doesn't matter for YOLO
            np.array([[0.25, 0.5, 0.2, 0.4], [0.7, 0.8, 0.2, 0.3]]),
        ),
        # Albumentations to cxcywh format
        (
            np.array([[0.175, 0.3, 0.325, 0.7], [0.65, 0.55, 0.85, 0.95]]),
            "cxcywh",
            (100, 200),
            np.array([[50, 50, 30, 40], [150, 75, 40, 40]]),
        ),
        # With additional columns
        (
            np.array([[0.05, 0.2, 0.2, 0.6, 1], [0.25, 0.6, 0.35, 0.9, 2]]),
            "coco",
            (100, 200),
            np.array([[10, 20, 30, 40, 1], [50, 60, 20, 30, 2]]),
        ),
        # Empty array
        (
            np.array([]).reshape(0, 4),
            "coco",
            (100, 200),
            np.array([]).reshape(0, 4),
        ),
    ],
)
def test_convert_bboxes_from_albumentations(bboxes, target_format, image_shape, expected):
    bbox_type = "obb" if target_format == "cxcywh" and bboxes.shape[1] >= 5 else "hbb"
    result = convert_bboxes_from_albumentations(bboxes, target_format, image_shape, bbox_type)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_convert_bboxes_from_albumentations_preserves_input():
    bboxes = np.array([[0.05, 0.2, 0.2, 0.6], [0.25, 0.6, 0.35, 0.9]])
    original_bboxes = bboxes.copy()
    convert_bboxes_from_albumentations(bboxes, "coco", (100, 200), "hbb")
    np.testing.assert_array_equal(bboxes, original_bboxes)


def test_convert_bboxes_from_albumentations_output_type():
    bboxes = np.array([[0.05, 0.2, 0.2, 0.6], [0.25, 0.6, 0.35, 0.9]])
    result = convert_bboxes_from_albumentations(bboxes, "coco", (100, 200), "hbb")
    assert isinstance(result, np.ndarray)
    assert result.dtype == bboxes.dtype


@pytest.mark.parametrize(
    "target_format, bboxes, image_shape, expected",
    [
        (
            "coco",
            np.array([[0.05, 0.2, 0.2, 0.6, 450.0]]),
            (100, 200),
            np.array([[10, 20, 30, 40, 450.0]]),
        ),
        (
            "pascal_voc",
            np.array([[0.05, 0.2, 0.2, 0.6, 450.0]]),
            (100, 200),
            np.array([[10, 20, 40, 60, 450.0]]),
        ),
        (
            "yolo",
            np.array([[0.15, 0.3, 0.35, 0.7, 450.0]]),
            (100, 200),
            np.array([[0.25, 0.5, 0.2, 0.4, 450.0]]),
        ),
        # cxcywh OBB: albumentations [cx±w/2, cy±h/2] = (0.175,0.3,0.325,0.7) -> cxcywh (50,50,30,40)
        (
            "cxcywh",
            np.array([[0.175, 0.3, 0.325, 0.7, 450.0]]),
            (100, 200),
            np.array([[50.0, 50.0, 30.0, 40.0, 450.0]]),
        ),
    ],
)
def test_convert_bboxes_from_albumentations_preserves_obb_angle(target_format, bboxes, image_shape, expected):
    bbox_type = "obb" if target_format == "cxcywh" and bboxes.shape[1] >= 5 else "hbb"
    result = convert_bboxes_from_albumentations(bboxes, target_format, image_shape, bbox_type)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


@pytest.mark.parametrize("target_format", ["invalid_format", "COCO", "Pascal_VOC"])
def test_convert_bboxes_from_albumentations_invalid_format(target_format):
    bboxes = np.array([[0.05, 0.2, 0.2, 0.6]])
    with pytest.raises(ValueError, match="Unknown target_format"):
        convert_bboxes_from_albumentations(bboxes, target_format, (100, 200), "hbb")


def test_convert_bboxes_from_albumentations_check_validity(mocker):
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4]])
    image_shape = (100, 200)
    mock_check_bboxes = mocker.patch("albumentations.core.bbox_utils.check_bboxes")

    convert_bboxes_from_albumentations(bboxes, "coco", image_shape, "hbb", check_validity=True)

    mock_check_bboxes.assert_called_once()


@pytest.mark.parametrize("target_format", ["coco", "pascal_voc", "cxcywh"])
def test_convert_bboxes_from_albumentations_calls_denormalize(target_format, mocker):
    bboxes = np.array([[0.05, 0.2, 0.2, 0.6]])
    image_shape = (100, 200)
    mock_denormalize_bboxes = mocker.patch("albumentations.core.bbox_utils.denormalize_bboxes", return_value=bboxes)

    convert_bboxes_from_albumentations(bboxes, target_format, image_shape, "hbb")

    mock_denormalize_bboxes.assert_called_once()


def test_coco_conversion_preserves_invalid_subtraction() -> None:
    boxes = np.array([[0, 0, 1, 1], [np.inf, 0, np.inf, 1]], dtype=np.float32)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="invalid value encountered in subtract"):
        convert_bboxes_from_albumentations(boxes, "coco", (64, 80), "hbb")


def test_convert_bboxes_from_albumentations_yolo_does_not_call_denormalize(mocker):
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4]])
    image_shape = (100, 200)
    mock_denormalize_bboxes = mocker.patch("albumentations.core.bbox_utils.denormalize_bboxes")

    convert_bboxes_from_albumentations(bboxes, "yolo", image_shape, "hbb")

    mock_denormalize_bboxes.assert_not_called()


@pytest.mark.parametrize(
    "original_format, image_shape",
    [
        ("coco", (100, 200)),
        ("pascal_voc", (100, 200)),
        ("yolo", (100, 200)),
        ("cxcywh", (100, 200)),
    ],
)
def test_round_trip_to_from_albumentations(original_format, image_shape):
    original_bboxes = np.array([[10, 20, 30, 40], [50, 60, 70, 80]])
    if original_format == "yolo":
        original_bboxes = np.array([[0.25, 0.3, 0.2, 0.2], [0.6, 0.7, 0.2, 0.2]])
    elif original_format == "cxcywh":
        original_bboxes = np.array([[50, 50, 30, 40], [150, 75, 40, 40]])

    # Convert to albumentations format
    albu_bboxes = convert_bboxes_to_albumentations(
        original_bboxes,
        original_format,
        image_shape,
        "hbb",
    )

    # Convert back to original format
    converted_bboxes = convert_bboxes_from_albumentations(
        albu_bboxes,
        original_format,
        image_shape,
        "hbb",
    )

    np.testing.assert_allclose(converted_bboxes, original_bboxes, rtol=1e-5)


@pytest.mark.parametrize(
    "target_format, image_shape",
    [
        ("coco", (100, 200)),
        ("pascal_voc", (100, 200)),
        ("yolo", (100, 200)),
        ("cxcywh", (100, 200)),
    ],
)
def test_round_trip_from_to_albumentations(target_format, image_shape):
    albu_bboxes = np.array([[0.05, 0.1, 0.15, 0.2], [0.25, 0.3, 0.35, 0.4]])

    # Convert from albumentations format
    converted_bboxes = convert_bboxes_from_albumentations(
        albu_bboxes,
        target_format,
        image_shape,
        "hbb",
    )

    # Convert back to albumentations format
    reconverted_bboxes = convert_bboxes_to_albumentations(
        converted_bboxes,
        target_format,
        image_shape,
        "hbb",
    )

    np.testing.assert_allclose(reconverted_bboxes, albu_bboxes, rtol=1e-5)


def test_cxcywh_roundtrip_pixel_values():
    """Explicit roundtrip test for cxcywh with pixel values (including half-integers)."""
    image_shape = (100, 200)
    # Center can be half-integer when converting from pixel corners
    original = np.array([[50.5, 25.5, 30, 40], [150, 75, 40, 40]])
    albu = convert_bboxes_to_albumentations(original, "cxcywh", image_shape, "hbb")
    back = convert_bboxes_from_albumentations(albu, "cxcywh", image_shape, "hbb")
    np.testing.assert_allclose(back, original, rtol=1e-5)


@pytest.mark.parametrize("angle_deg", [0, 90, 180, -90])
def test_convert_bboxes_cxcywh_obb_corners_match_boxpoints(angle_deg: int) -> None:
    """Cxcywh OBB: convert -> denormalize -> obb_to_polygons yields same corners as cv2.boxPoints."""
    shape = (200, 300)
    bbox = np.array([[150.0, 100.0, 60.0, 40.0, float(angle_deg)]], dtype=np.float32)

    albu = convert_bboxes_to_albumentations(bbox, "cxcywh", shape, "obb", check_validity=False)
    internal_px = np.column_stack(
        [denormalize_bboxes(albu[:, :4], shape), albu[:, 4:5]],
    )
    pipeline_corners = obb_to_polygons(internal_px)[0]

    direct_corners = np.array(
        [cv2.boxPoints(((bbox[0, 0], bbox[0, 1]), (bbox[0, 2], bbox[0, 3]), bbox[0, 4]))],
        dtype=np.float32,
    )[0]

    assert obb_corners_equivalent(
        pipeline_corners,
        direct_corners,
        rtol=1e-5,
        atol=1e-4,
    ), f"Pipeline != boxPoints for angle {angle_deg}"


@pytest.mark.parametrize("angle_deg", [0, 90, 180])
def test_convert_bboxes_cxcywh_obb_roundtrip_preserves_corners(angle_deg: int) -> None:
    """Cxcywh OBB roundtrip: albu -> cxcywh -> albu preserves corners (obb_to_polygons)."""
    shape = (100, 200)
    bboxes_alb = np.array([[0.2, 0.2, 0.6, 0.5, float(angle_deg)]], dtype=np.float32)
    internal_orig = np.column_stack(
        [denormalize_bboxes(bboxes_alb[:, :4], shape), bboxes_alb[:, 4:5]],
    )
    corners_orig = obb_to_polygons(internal_orig)

    cxcywh = convert_bboxes_from_albumentations(bboxes_alb, "cxcywh", shape, "obb")
    back_alb = convert_bboxes_to_albumentations(cxcywh, "cxcywh", shape, "obb")
    internal_back = np.column_stack(
        [denormalize_bboxes(back_alb[:, :4], shape), back_alb[:, 4:5]],
    )
    corners_back = obb_to_polygons(internal_back)

    assert obb_corners_equivalent(
        corners_orig[0],
        corners_back[0],
        rtol=1e-5,
        atol=1e-5,
    ), f"Roundtrip corner mismatch for angle {angle_deg}"


@pytest.mark.parametrize(
    "cx,cy,w,h,angle",
    [
        (50, 50, 30, 40, 0.0),
        (137, 137, 1, 1, 0.0),  # tiny square
        (100, 100, 200, 5, 90.0),  # thin rect
    ],
)
def test_convert_bboxes_cxcywh_obb_edge_cases(
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle: float,
) -> None:
    """Cxcywh OBB conversion handles edge cases: tiny, thin, axis-aligned."""
    shape = (200, 300)
    bbox = np.array([[cx, cy, w, h, angle]], dtype=np.float32)
    result = convert_bboxes_to_albumentations(bbox, "cxcywh", shape, "obb", check_validity=False)
    assert result.shape == (1, 5)
    assert 0 <= result[0, 0] <= 1 and 0 <= result[0, 1] <= 1
    assert 0 <= result[0, 2] <= 1 and 0 <= result[0, 3] <= 1
    assert -90 <= result[0, 4] < 90


def test_obb_to_polygons_and_back_preserves_extra():
    bboxes = np.array([[0.25, 0.25, 0.75, 0.75, 30.0, 7.0]], dtype=np.float32)
    polys = obb_to_polygons(bboxes)
    assert polys.shape == (1, 4, 2)

    restored = polygons_to_obb(polys, extra_fields=bboxes[:, 5:])
    np.testing.assert_allclose(restored[:, :4], bboxes[:, :4], rtol=1e-5, atol=1e-5)
    assert restored.shape[1] == bboxes.shape[1]
    np.testing.assert_allclose(restored[:, 5:], bboxes[:, 5:])


@pytest.mark.parametrize(
    "fn, transform_poly",
    [
        (fgeometric.bboxes_hflip, lambda p: np.stack([1 - p[..., 0], p[..., 1]], axis=-1)),
        (fgeometric.bboxes_vflip, lambda p: np.stack([p[..., 0], 1 - p[..., 1]], axis=-1)),
    ],
)
def test_obb_flip_matches_polygon_transform(
    fn: Callable[[np.ndarray], np.ndarray],
    transform_poly: Callable[[np.ndarray], np.ndarray],
):
    bboxes = np.array([[0.1, 0.2, 0.4, 0.5, 25.0, 3.0]], dtype=np.float32)

    # Direct OBB transformation
    after_bboxes = fn(bboxes, bbox_type="obb")

    # Polygon-based transformation path (convert OBB -> polygons -> transform -> OBB)
    polys = obb_to_polygons(bboxes)
    transformed_polys = transform_poly(polys)
    polygons_to_obb(transformed_polys, extra_fields=bboxes[:, 5:])

    after_polys = obb_to_polygons(after_bboxes)
    expected_polys = transformed_polys
    assert obb_corners_equivalent(after_polys[0], expected_polys[0], rtol=1e-5, atol=1e-5)


def test_obb_rot90_updates_corners():
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4, 15.0, 5.0]], dtype=np.float32)
    rotated = fgeometric.bboxes_rot90(bboxes, "r90", bbox_type="obb")

    cx = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
    cy = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
    w = bboxes[:, 2] - bboxes[:, 0]
    h = bboxes[:, 3] - bboxes[:, 1]
    angle = bboxes[:, 4]

    exp_cx = cy
    exp_cy = 1 - cx
    exp_w = h
    exp_h = w
    # The local axes exchange under a quarter turn, so the canonical width-edge angle is unchanged.
    exp_angle = angle

    expected = np.column_stack(
        [
            exp_cx - exp_w * 0.5,
            exp_cy - exp_h * 0.5,
            exp_cx + exp_w * 0.5,
            exp_cy + exp_h * 0.5,
            exp_angle,
            bboxes[:, 5:],
        ],
    )
    np.testing.assert_allclose(rotated, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "bbox_format, bboxes, labels, expected_angle",
    [
        ("pascal_voc", [[10, 20, 40, 60, 450.0]], [1], 450.0),
        ("coco", [[10, 20, 30, 40, 450.0]], [2], 450.0),
        ("yolo", [[0.25, 0.5, 0.2, 0.4, 450.0]], [3], 450.0),
        ("cxcywh", [[50, 50, 30, 40, 450.0]], [1], 0.0),  # 450°→canonical 0° via boxPoints+polygons_to_obb
    ],
)
def test_bbox_processor_roundtrip_with_angle_and_labels(bbox_format, bboxes, labels, expected_angle):
    params = BboxParams(coord_format=bbox_format, label_fields=["labels"], bbox_type="obb", clip_after_transform=False)
    processor = BboxProcessor(params)

    data = {
        "image": np.zeros((100, 200, 3)),
        "bboxes": np.array(bboxes, dtype=np.float32),
        "labels": labels,
    }

    processor.preprocess(data)
    processed_data = processor.postprocess(data)

    assert processed_data["labels"] == labels
    out_bbox = np.array(processed_data["bboxes"][0])
    in_bbox = np.array(bboxes[0])
    np.testing.assert_allclose(out_bbox[:2], in_bbox[:2], rtol=1e-6)  # cx, cy
    # cxcywh OBB: (w, h) order may differ per minAreaRect; accept (min,max) match
    out_w, out_h = out_bbox[2], out_bbox[3]
    in_w, in_h = in_bbox[2], in_bbox[3]
    np.testing.assert_allclose([min(out_w, out_h), max(out_w, out_h)], [min(in_w, in_h), max(in_w, in_h)], rtol=1e-6)
    np.testing.assert_allclose(out_bbox[4], expected_angle)


@pytest.mark.parametrize(
    "transform",
    [
        A.Perspective(scale=(0.05, 0.05), p=1.0),
    ],
)
def test_obb_supported_for_perspective(transform):
    """Smoke test: verify OBB works with Perspective transform."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4, 10.0]], dtype=np.float32)
    aug = A.Compose([transform], bbox_params=A.BboxParams(coord_format="albumentations", bbox_type="obb"), strict=True)
    aug(image=image, bboxes=bboxes)


def test_cxcywh_obb_compose_roundtrip():
    """Verify cxcywh + OBB works through Compose with geometric transform."""
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    bboxes = np.array([[50, 50, 30, 40, 45.0]], dtype=np.float32)
    aug = A.Compose(
        [A.RandomRotate90(p=1.0)],
        bbox_params=A.BboxParams(coord_format="cxcywh", bbox_type="obb", clip_after_transform=False),
        strict=True,
        seed=137,
    )
    result = aug(image=image, bboxes=bboxes)
    assert len(result["bboxes"]) == 1
    assert result["bboxes"].shape[1] >= 5


def test_perspective_bboxes_obb_identity():
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4, 15.0, 7.0]], dtype=np.float32)
    image_shape = (100, 200)
    matrix = np.eye(3, dtype=np.float32)
    transformed = fgeometric.perspective_bboxes(
        bboxes,
        image_shape,
        matrix,
        max_width=image_shape[1],
        max_height=image_shape[0],
        keep_size=True,
        bbox_type="obb",
    )
    expected_bboxes = polygons_to_obb(obb_to_polygons(bboxes), extra_fields=bboxes[:, 5:])
    expected_polys = obb_to_polygons(expected_bboxes)
    after_polys = obb_to_polygons(transformed)
    assert obb_corners_equivalent(after_polys[0], expected_polys[0], rtol=1e-5, atol=1e-5)


def test_check_bboxes_valid():
    valid_bboxes = np.array(
        [
            [0.1, 0.2, 0.3, 0.4, 2],
            [0.5, 0.6, 0.7, 0.8, 3],
            [0, 0, 1, 1, 0],
            [0.1, 0.1, 0.2, 0.2, 1],  # with additional column
        ],
    )
    check_bboxes(valid_bboxes)  # Should not raise any exception


@pytest.mark.parametrize(
    "invalid_bbox, error_message",
    [
        (np.array([[1.1, 0.2, 0.3, 0.4]]), "Expected x_min for bbox"),
        (np.array([[0.1, 1.2, 0.3, 0.4]]), "Expected y_min for bbox"),
        (np.array([[0.1, 0.2, 1.3, 0.4]]), "Expected x_max for bbox"),
        (np.array([[0.1, 0.2, 0.3, 1.4]]), "Expected y_max for bbox"),
        (np.array([[-0.1, 0.2, 0.3, 0.4]]), "Expected x_min for bbox"),
    ],
)
def test_check_bboxes_out_of_range(invalid_bbox, error_message):
    with pytest.raises(ValueError, match=error_message):
        check_bboxes(invalid_bbox)


def test_check_bboxes_x_max_less_than_x_min():
    invalid_bbox = np.array([[0.3, 0.2, 0.1, 0.4]])
    with pytest.raises(ValueError, match="x_max is less than or equal to x_min"):
        check_bboxes(invalid_bbox)


def test_check_bboxes_y_max_less_than_y_min():
    invalid_bbox = np.array([[0.1, 0.4, 0.3, 0.2]])
    with pytest.raises(ValueError, match="y_max is less than or equal to y_min"):
        check_bboxes(invalid_bbox)


def test_check_bboxes_close_to_zero():
    valid_bbox = np.array([[1e-8, 0.2, 0.3, 0.4]])
    check_bboxes(valid_bbox)  # Should not raise any exception


def test_check_bboxes_close_to_one():
    valid_bbox = np.array([[0.1, 0.2, 0.3, 1 - 1e-8]])
    check_bboxes(valid_bbox)  # Should not raise any exception


def test_check_bboxes_empty():
    empty_bboxes = np.array([]).reshape(0, 4)
    check_bboxes(empty_bboxes)  # Should not raise any exception


def test_check_bboxes_multiple_invalid():
    invalid_bboxes = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [1.1, 0.2, 0.3, 0.4],  # invalid x_min
            [0.5, 0.6, 0.7, 0.8],
            [0.3, 0.2, 0.1, 0.4],  # invalid x_max < x_min
        ],
    )
    with pytest.raises(ValueError, match="Expected x_min for bbox"):
        check_bboxes(invalid_bboxes)


@pytest.mark.parametrize(
    "bbox",
    [
        np.array([[0, 0.2, 0.3, 0.4]]),
        np.array([[0.1, 0, 0.3, 0.4]]),
        np.array([[0.1, 0.2, 1, 0.4]]),
        np.array([[0.1, 0.2, 0.3, 1]]),
    ],
)
def test_check_bboxes_exact_zero_and_one(bbox):
    check_bboxes(bbox)  # Should not raise any exception


def test_check_bboxes_additional_columns():
    valid_bboxes = np.array(
        [
            [0.1, 0.2, 0.3, 0.4, 1, 2, 3],
            [0.5, 0.6, 0.7, 0.8, 4, 5, 6],
        ],
    )
    check_bboxes(valid_bboxes)  # Should not raise any exception


@pytest.mark.parametrize(
    "bboxes, image_shape, min_area, min_visibility, min_width, min_height, expected",
    [
        (
            np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]]),
            (100, 100),
            0,
            0,
            0,
            0,
            np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]]),
        ),
        (
            np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]]),
            (100, 100),
            200,
            0,
            0,
            0,
            np.array([]).reshape(0, 4),
        ),
        (
            np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]]),
            (100, 100),
            0,
            0.5,
            0,
            0,
            np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]]),
        ),
        (
            np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.5, 0.4], [0.5, 0.5, 0.7, 0.6]]),
            (100, 100),
            0,
            0,
            15,
            0,
            np.array([[0.3, 0.3, 0.5, 0.4], [0.5, 0.5, 0.7, 0.6]]),
        ),
        (
            np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.5], [0.5, 0.5, 0.6, 0.7]]),
            (100, 100),
            0,
            0,
            0,
            15,
            np.array([[0.3, 0.3, 0.4, 0.5], [0.5, 0.5, 0.6, 0.7]]),
        ),
        (
            np.array([[0.1, 0.1, 0.2, 0.2, 1], [0.3, 0.3, 0.4, 0.4, 2], [0.5, 0.5, 0.6, 0.7, 3]]),
            (100, 100),
            200,
            0,
            0,
            0,
            np.array([[0.5, 0.5, 0.6, 0.7, 3]]),
        ),
        (
            np.array([[0.1, 0.1, 0.2, 0.2, 1], [0.3, 0.3, 0.4, 0.4, 2], [0.5, 0.5, 0.6, 0.7, 3]]),
            (100, 100),
            300,
            0,
            0,
            0,
            np.array([]).reshape(0, 5),  # Preserve 5 columns from input
        ),
        (
            np.array([]),
            (100, 100),
            0,
            0,
            0,
            0,
            np.array([]).reshape(0, 4),
        ),
        (
            np.array([[0.1, 0.1, 0.2, 0.2]]),
            (100, 100),
            101,
            0,
            0,
            0,
            np.array([]).reshape(0, 4),
        ),
    ],
)
def test_filter_bboxes(bboxes, image_shape, min_area, min_visibility, min_width, min_height, expected):
    result = filter_bboxes(bboxes, image_shape, "hbb", min_area, min_visibility, min_width, min_height)
    np.testing.assert_array_almost_equal(result, expected)


def test_filter_bboxes_preserves_input():
    bboxes = np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]])
    original_bboxes = bboxes.copy()
    image_shape = (100, 100)

    filter_bboxes(bboxes, image_shape, "hbb")

    np.testing.assert_array_equal(bboxes, original_bboxes)


def test_filter_bboxes_output_type():
    bboxes = np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]])
    image_shape = (100, 100)

    result = filter_bboxes(bboxes, image_shape, "hbb")

    assert isinstance(result, np.ndarray)
    assert result.dtype == bboxes.dtype


def test_filter_bboxes_clipping():
    bboxes = np.array([[-0.1, -0.1, 1.1, 1.1], [0.3, 0.3, 0.4, 0.4]])
    image_shape = (100, 100)

    result = filter_bboxes(bboxes, image_shape, "hbb")

    expected = np.array([[0.0, 0.0, 1.0, 1.0], [0.3, 0.3, 0.4, 0.4]])
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_filter_bboxes_rejects_fully_clipped_box_with_zero_thresholds():
    bboxes = np.array([[-0.1, -0.1, 0.0, 0.0], [0.25, 0.25, 0.75, 0.75]])

    filtered, keep_mask = filter_bboxes_with_mask(
        bboxes,
        (100, 100),
        "hbb",
        min_area=0,
        min_visibility=0,
        min_width=0,
        min_height=0,
    )

    np.testing.assert_array_equal(filtered, bboxes[1:])
    np.testing.assert_array_equal(keep_mask, [False, True])


def test_filter_bboxes_noop():
    in_data = dict(
        image=np.ones((100, 100, 3)),
        bboxes=np.array([[0.1, 0.2, 1e-3, 1e-3]]),
        classes=np.array([1]),
    )
    bbox_conf = A.core.bbox_utils.BboxParams(coord_format="yolo", label_fields=["classes"], min_area=1.0)
    transf = A.Compose([A.NoOp(p=1.0)], bbox_params=bbox_conf, is_check_shapes=False, strict=True)

    out_data = transf(**in_data)

    assert out_data["bboxes"].shape[0] == 0
    assert len(out_data["classes"]) == 0


@pytest.mark.parametrize(
    "bboxes, erosion_rate, expected",
    [
        (np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]]), 0, np.array([0.1, 0.1, 0.6, 0.6])),
        (np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]]), 0.5, np.array([0.225, 0.225, 0.475, 0.475])),
        (np.array([[0.1, 0.1, 0.5, 0.5]]), 0, np.array([0.1, 0.1, 0.5, 0.5])),
        (np.array([[0.1, 0.1, 0.5, 0.5]]), 1, None),
        (np.array([]), 0, None),
        (np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4]]), 1, None),
        (np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]]), 0.9, np.array([0.325, 0.325, 0.375, 0.375])),
    ],
)
def test_union_of_bboxes(bboxes, erosion_rate, expected):
    result = union_of_bboxes(bboxes, erosion_rate)
    if expected is None:
        assert result is None
    else:
        np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_union_of_bboxes_single_bbox():
    bbox = np.array([[0.1, 0.1, 0.5, 0.5]])
    result = union_of_bboxes(bbox, 0.5)
    expected = np.array([0.2, 0.2, 0.4, 0.4])
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_union_of_bboxes_output_type():
    bboxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]])
    result = union_of_bboxes(bboxes, 0)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32


def test_union_of_bboxes_additional_columns():
    bboxes = np.array([[0.1, 0.1, 0.5, 0.5, 1], [0.2, 0.2, 0.6, 0.6, 2]])
    result = union_of_bboxes(bboxes, 0)
    expected = np.array([0.1, 0.1, 0.6, 0.6])
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_union_of_bboxes_edge_case():
    bboxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.5, 0.5]])
    result = union_of_bboxes(bboxes, 0.999999)
    assert result is None


def test_union_of_bboxes_precision():
    bboxes = np.array([[0.12345678, 0.12345678, 0.87654321, 0.87654321]])
    result = union_of_bboxes(bboxes, 0)
    np.testing.assert_allclose(result, bboxes[0], rtol=1e-7)


@pytest.mark.parametrize(
    "bbox_format, bboxes, labels",
    [
        ("coco", [[15, 12, 30, 40], [50, 50, 15, 40]], ["cat", "dog"]),
        ("pascal_voc", [[15, 12, 30, 40], [50, 50, 55, 60]], [1, 2]),
        ("albumentations", [[0.2, 0.3, 0.4, 0.5], [0.1, 0.1, 0.3, 0.3]], ["label1", "label2"]),
        ("yolo", [[0.15, 0.22, 0.3, 0.4], [0.5, 0.5, 0.15, 0.4]], [0, 3]),
        ("cxcywh", [[30, 31, 20, 40], [70, 55, 30, 30]], ["a", "b"]),
    ],
)
def test_bbox_processor_roundtrip(bbox_format, bboxes, labels):
    params = BboxParams(coord_format=bbox_format, label_fields=["labels"])
    processor = BboxProcessor(params)

    data = {
        "image": np.zeros((100, 100, 3)),
        "bboxes": np.array(bboxes, dtype=np.float32),
        "labels": labels,
    }

    # Preprocess
    processor.preprocess(data)

    # Postprocess
    processed_data = processor.postprocess(data)

    # Check that the original bboxes and labels are recovered
    np.testing.assert_allclose(processed_data["bboxes"], bboxes, atol=1e-6, rtol=1e-5, equal_nan=False)
    assert processed_data["labels"] == labels


@pytest.mark.parametrize(
    "bbox_format, bboxes, labels1, labels2",
    [
        ("coco", [[15, 12, 30, 40], [50, 50, 15, 40]], ["cat", "dog"], [1, 2]),
        ("pascal_voc", [[15, 12, 30, 40], [50, 50, 55, 60]], [1, 2], ["label1", "label2"]),
        ("albumentations", [[0.2, 0.3, 0.4, 0.5], [0.1, 0.1, 0.3, 0.3]], ["label1", "label2"], [0, 1]),
        ("yolo", [[0.15, 0.22, 0.3, 0.4], [0.5, 0.5, 0.15, 0.4]], [0, 1], ["type1", "type2"]),
        ("cxcywh", [[30, 31, 20, 40], [70, 55, 30, 30]], [1, 2], ["x", "y"]),
    ],
)
def test_bbox_processor_roundtrip_multiple_labels(bbox_format, bboxes, labels1, labels2):
    params = BboxParams(coord_format=bbox_format, label_fields=["labels1", "labels2"])
    processor = BboxProcessor(params)

    data = {
        "image": np.zeros((100, 100, 3)),
        "bboxes": np.array(bboxes, dtype=np.float32),
        "labels1": labels1,
        "labels2": labels2,
    }

    # Preprocess
    processor.preprocess(data)

    # Postprocess
    processed_data = processor.postprocess(data)

    # Check that the original bboxes and labels are recovered
    np.testing.assert_allclose(processed_data["bboxes"], bboxes, atol=1e-6, rtol=1e-5, equal_nan=False)
    assert processed_data["labels1"] == labels1
    assert processed_data["labels2"] == labels2


@pytest.mark.parametrize(
    ["bboxes", "bbox_format", "labels"],
    [
        ([(20, 30, 40, 50)], "coco", [1]),
        ([(20, 30, 40, 50, 99), (10, 40, 30, 20, 9)], "coco", None),
        ([(20, 30, 60, 80)], "pascal_voc", [2]),
        ([(20, 30, 60, 80, 99)], "pascal_voc", None),
        ([(0.1, 0.2, 0.1, 0.2)], "yolo", [2]),
        ([(0.1, 0.2, 0.1, 0.2, 99)], "yolo", None),
        ([(50, 50, 30, 40)], "cxcywh", [1]),
        ([(50, 50, 30, 40, 99)], "cxcywh", None),
    ],
)
def test_compose_with_bbox_noop(
    bboxes,
    bbox_format: str,
    labels: list[int] | None,
) -> None:
    image = np.ones((100, 100, 3))
    if labels is not None:
        aug = Compose(
            [NoOp(p=1.0)],
            bbox_params={"coord_format": bbox_format, "label_fields": ["labels"]},
            strict=True,
        )
        transformed = aug(image=image, bboxes=np.array(bboxes, dtype=np.float32), labels=labels)
    else:
        aug = Compose([NoOp(p=1.0)], bbox_params={"coord_format": bbox_format}, strict=True)
        transformed = aug(image=image, bboxes=np.array(bboxes, dtype=np.float32))
    np.testing.assert_array_equal(transformed["image"], image)
    np.testing.assert_allclose(transformed["bboxes"], bboxes, rtol=1e-5, atol=1e-8, equal_nan=False)


@pytest.mark.parametrize(
    ["bboxes", "bbox_format", "labels"],
    [
        [[(20, 30, 60, 80)], "pascal_voc", {"label": [1]}],
        [np.empty((0, 4), dtype=np.float32), "pascal_voc", {}],
        [np.empty((0, 4), dtype=np.float32), "pascal_voc", {"label": []}],
        [[(20, 30, 60, 80)], "pascal_voc", {"id": [3]}],
        [[(20, 30, 60, 80), (30, 40, 40, 50)], "pascal_voc", {"id": [3, 1]}],
        [
            [(20, 30, 60, 80, 1, 11), (30, 40, 40, 50, 2, 22)],
            "pascal_voc",
            {"id": [3, 1]},
        ],
        [[(20, 30, 60, 80, 1, 11), (30, 40, 40, 50, 2, 22)], "pascal_voc", {}],
        [
            [(20, 30, 60, 80, 1, 11), (30, 40, 40, 50, 2, 21)],
            "pascal_voc",
            {"id": [31, 32], "subclass": [311, 321]},
        ],
    ],
)
def test_compose_with_bbox_noop_label_outside(
    bboxes,
    bbox_format: str,
    labels: dict[str, list[int]],
) -> None:
    image = np.ones((100, 100, 3))
    aug = Compose(
        [NoOp(p=1.0)],
        bbox_params={"coord_format": bbox_format, "label_fields": list(labels.keys())},
        strict=True,
    )
    transformed = aug(image=image, bboxes=np.array(bboxes, dtype=np.float32), **labels)
    np.testing.assert_array_equal(transformed["image"], image)
    if len(bboxes) == 0:
        assert len(transformed["bboxes"]) == 0
    else:
        np.testing.assert_allclose(transformed["bboxes"], bboxes, rtol=1e-5, atol=1e-8, equal_nan=False)
    for k, v in labels.items():
        assert transformed[k] == v


def test_random_sized_crop_size() -> None:
    image = np.ones((100, 100, 3))
    bboxes = np.array([[0.2, 0.3, 0.6, 0.8, 2], [0.3, 0.4, 0.7, 0.9, 99]], dtype=np.float32)
    aug = A.Compose(
        [RandomSizedCrop(min_max_height=(70, 90), size=(50, 50), p=1.0)],
        bbox_params={"coord_format": "albumentations"},
        seed=42,
        strict=True,
    )
    transformed = aug(image=image, bboxes=bboxes)
    assert transformed["image"].shape == (50, 50, 3)
    assert len(bboxes) == len(transformed["bboxes"])


def test_random_resized_crop_size() -> None:
    image = np.ones((100, 100, 3))
    bboxes = np.array([[0.2, 0.3, 0.6, 0.8, 2], [0.3, 0.4, 0.7, 0.9, 99]], dtype=np.float32)
    aug = A.Compose(
        [RandomResizedCrop(size=(50, 50), p=1.0)],
        bbox_params={"coord_format": "albumentations"},
        seed=42,
        strict=True,
    )
    transformed = aug(image=image, bboxes=bboxes)
    assert transformed["image"].shape == (50, 50, 3)
    assert len(bboxes) == len(transformed["bboxes"])


def test_random_rotate() -> None:
    image = np.ones((192, 192, 3))
    bboxes = np.array([[78, 42, 142, 80, 1], [32, 12, 42, 72, 2]], dtype=np.float32)
    aug = A.Compose(
        [Rotate(angle_range=(-15, 15), p=1.0, border_mode=cv2.BORDER_CONSTANT)],
        bbox_params={"coord_format": "pascal_voc"},
        strict=True,
    )
    transformed = aug(image=image, bboxes=bboxes)
    assert len(bboxes) == len(transformed["bboxes"])


def test_crop_boxes_replay_compose() -> None:
    image = np.ones((512, 384, 3))
    bboxes = np.array([[78, 42, 142, 80], [32, 12, 42, 72], [200, 100, 300, 200]], dtype=np.float32)
    labels = [0, 1, 2]
    transform = ReplayCompose(
        [RandomCrop(256, 256, p=1.0)],
        bbox_params=BboxParams(
            coord_format="pascal_voc",
            min_area=16,
            label_fields=["labels"],
        ),
    )

    input_data = dict(image=image, bboxes=bboxes, labels=labels)
    transformed = transform(**input_data)
    transformed2 = ReplayCompose.replay(transformed["replay"], **input_data)

    np.testing.assert_almost_equal(transformed["bboxes"], transformed2["bboxes"])


def test_bounding_box_partially_outside_no_clip() -> None:
    """Test error is raised when bounding box exceeds image boundaries without clipping."""
    transform = Compose(
        [NoOp()],
        bbox_params={"coord_format": "pascal_voc", "label_fields": ["labels"]},
    )

    # Bounding box that exceeds the image dimensions
    bbox = [110, 50, 140, 90]  # x_min, y_min, x_max, y_max in pixel values
    labels = [1]

    # Test should raise an error since bbox is out of image bounds and clipping is not enabled
    with pytest.raises(ValueError):
        transform(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            bboxes=np.array([bbox], dtype=np.float32),
            labels=labels,
        )


@pytest.mark.parametrize(
    "image_size, bbox, expected_bbox",
    [
        ((100, 100), (-10, -10, 110, 110), (0, 0, 100, 100)),
        ((200, 200), (-20, -20, 220, 220), (0, 0, 200, 200)),
        ((50, 50), (-5, -5, 55, 55), (0, 0, 50, 50)),
    ],
)
def test_bounding_box_outside_clip(
    image_size: tuple[int, int],
    bbox,
    expected_bbox,
) -> None:
    transform = Compose(
        [A.NoOp()],
        bbox_params={"coord_format": "pascal_voc", "label_fields": ["labels"], "clip_bboxes_on_input": True},
        strict=True,
    )
    transformed = transform(
        image=np.zeros((*image_size, 3), dtype=np.uint8),
        bboxes=np.array([bbox], dtype=np.float32),
        labels=[1],
    )
    np.testing.assert_almost_equal(transformed["bboxes"][0], expected_bbox)


@pytest.mark.parametrize(
    "bbox, expected_bbox",
    [
        ((1, 1, 1, 1), (2, 1, 1, 1)),
        ((0, 1, 1, 1), (3, 1, 1, 1)),
        ((1, 0, 1, 1), (2, 0, 1, 1)),
        ((0, 0, 1, 1), (3, 0, 1, 1)),
    ],
)
def test_bounding_box_hflip(bbox, expected_bbox) -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        bbox_params=A.BboxParams(coord_format="coco", label_fields=[]),
        strict=True,
    )

    transformed = transform(image=image, bboxes=np.array([bbox], dtype=np.float32))

    np.testing.assert_almost_equal(transformed["bboxes"][0], expected_bbox)


@pytest.mark.parametrize(
    "bbox, expected_bbox",
    [
        ((1, 1, 1, 1), (1, 2, 1, 1)),
        ((0, 1, 1, 1), (0, 2, 1, 1)),
        ((1, 0, 1, 1), (1, 3, 1, 1)),
        ((0, 0, 1, 1), (0, 3, 1, 1)),
    ],
)
def test_bounding_box_vflip(bbox, expected_bbox) -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    transform = A.Compose(
        [A.VerticalFlip(p=1.0)],
        bbox_params=A.BboxParams(coord_format="coco", label_fields=[]),
        strict=True,
    )

    transformed = transform(image=image, bboxes=np.array([bbox], dtype=np.float32))

    np.testing.assert_almost_equal(transformed["bboxes"][0], expected_bbox)


@pytest.mark.parametrize(
    "get_transform",
    [
        lambda sign: A.Affine(translate_px=(sign * 2, sign * 2), border_mode=cv2.BORDER_CONSTANT, fill=255),
        lambda sign: A.ShiftScaleRotate(
            shift_range=(sign * 0.02, sign * 0.02),
            scale_range=(0, 0),
            rotate_range=(0, 0),
            border_mode=cv2.BORDER_CONSTANT,
            fill=255,
        ),
    ],
)
@pytest.mark.parametrize(
    ["bboxes", "expected", "min_visibility", "sign"],
    [
        [[(0, 0, 10, 10, 1)], [], 0.9, -1],
        [[(0, 0, 10, 10, 1)], [(0, 0, 8, 8, 1)], 0.6, -1],
        [[(90, 90, 100, 100, 1)], [], 0.9, 1],
        [[(90, 90, 100, 100, 1)], [(92, 92, 100, 100, 1)], 0.49, 1],
    ],
)
def test_bbox_clipping(
    get_transform: Callable[[int], BasicTransform],
    bboxes,
    expected,
    min_visibility: float,
    sign: int,
) -> None:
    image = np.zeros([100, 100, 3], dtype=np.uint8)
    transform = get_transform(sign)
    transform.p = 1
    aug = A.Compose(
        [transform],
        bbox_params=A.BboxParams(coord_format="pascal_voc", min_visibility=min_visibility),
        strict=True,
    )

    res = aug(image=image, bboxes=np.array(bboxes, dtype=np.float32))["bboxes"]
    if len(expected) == 0:
        assert len(res) == 0
    else:
        np.testing.assert_allclose(res, expected, rtol=1e-5, atol=1e-5)


def test_bbox_clipping_perspective() -> None:
    transform = A.Compose(
        [A.Perspective(scale=(0.05, 0.05), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", min_visibility=0.6),
        seed=42,
        strict=True,
    )

    image = np.empty([1000, 1000, 3], dtype=np.uint8)
    bboxes = np.array([[0, 0, 100, 100, 1]])
    res = transform(image=image, bboxes=bboxes)["bboxes"]
    assert len(res) == 0


@pytest.mark.parametrize(
    "pad_top, pad_bottom, pad_left, pad_right, image_shape, expected",
    [
        # Symmetric padding
        (100, 100, 100, 100, (100, 100), {"grid_shape": (3, 3), "original_position": (1, 1)}),  # Exact multiple
        (150, 150, 150, 150, (100, 100), {"grid_shape": (5, 5), "original_position": (2, 2)}),  # Rounded up
        (50, 50, 50, 50, (100, 100), {"grid_shape": (3, 3), "original_position": (1, 1)}),  # Less than image size
        # Asymmetric padding
        (100, 0, 100, 0, (100, 100), {"grid_shape": (2, 2), "original_position": (1, 1)}),
        (0, 100, 0, 100, (100, 100), {"grid_shape": (2, 2), "original_position": (0, 0)}),
        (100, 50, 75, 25, (100, 100), {"grid_shape": (3, 3), "original_position": (1, 1)}),
        # Edge cases
        (0, 0, 0, 0, (100, 100), {"grid_shape": (1, 1), "original_position": (0, 0)}),  # No padding
        (1, 1, 1, 1, (100, 100), {"grid_shape": (3, 3), "original_position": (1, 1)}),  # Minimal padding
        # Different image dimensions
        (100, 100, 50, 50, (50, 100), {"grid_shape": (5, 3), "original_position": (2, 1)}),
        # Large padding
        (500, 500, 500, 500, (100, 100), {"grid_shape": (11, 11), "original_position": (5, 5)}),
        # Asymmetric image dimensions
        (100, 100, 100, 100, (200, 100), {"grid_shape": (3, 3), "original_position": (1, 1)}),
        # Very small image dimensions
        (10, 10, 10, 10, (5, 5), {"grid_shape": (5, 5), "original_position": (2, 2)}),
        # Very large image dimensions
        (1000, 1000, 1000, 1000, (10000, 10000), {"grid_shape": (3, 3), "original_position": (1, 1)}),
        # Zero padding on some sides
        (100, 0, 0, 100, (100, 100), {"grid_shape": (2, 2), "original_position": (1, 0)}),
        # Padding smaller than image on some sides, larger on others
        (50, 150, 25, 175, (100, 100), {"grid_shape": (4, 4), "original_position": (1, 1)}),
    ],
)
def test_get_pad_grid_dimensions(pad_top, pad_bottom, pad_left, pad_right, image_shape, expected):
    result = fgeometric.get_pad_grid_dimensions(pad_top, pad_bottom, pad_left, pad_right, image_shape)
    assert result == expected, f"Expected {expected}, but got {result}"


def test_get_pad_grid_dimensions_float_values():
    result = fgeometric.get_pad_grid_dimensions(10.5, 10.5, 10.5, 10.5, (100, 100))
    assert result == {
        "grid_shape": (3, 3),
        "original_position": (1, 1),
    }, "Function should handle float inputs by implicit conversion to int"


@pytest.mark.parametrize(
    "image_shape, bboxes, pad_params, expected_bboxes",
    [
        (
            (128, 96, 3),
            np.array([[5, 60, 40, 110, 0]]),  # input bboxes (scaled down)
            (128, 128, 96, 96),  # (pad_top, pad_bottom, pad_left, pad_right)
            np.array(
                [
                    (57.0, 19.0, 92.0, 69.0, 0.0),
                    (101.0, 19.0, 136.0, 69.0, 0.0),
                    (247.0, 19.0, 282.0, 69.0, 0.0),
                    (57.0, 188.0, 92.0, 238.0, 0.0),
                    (101.0, 188.0, 136.0, 238.0, 0.0),
                    (247.0, 188.0, 282.0, 238.0, 0.0),
                    (57.0, 273.0, 92.0, 323.0, 0.0),
                    (101.0, 273.0, 136.0, 323.0, 0.0),
                    (247.0, 273.0, 282.0, 323.0, 0.0),
                ],
            ),
        ),
        # Add more test cases here
    ],
)
def test_pad_bboxes_with_reflection(image_shape, bboxes, pad_params, expected_bboxes):
    pad_top, pad_bottom, pad_left, pad_right = pad_params
    image_shape[:2]

    result = fgeometric.pad_bboxes(
        bboxes,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        border_mode=cv2.BORDER_REFLECT_101,
        image_shape=image_shape[:2],
    )

    np.testing.assert_array_almost_equal(result, expected_bboxes, decimal=1)


# Test case for non-reflect border mode
@pytest.mark.parametrize(
    "image_shape, bboxes, pad_params, expected_bboxes",
    [
        (
            (100, 100, 3),  # image shape
            np.array([[20, 20, 80, 80, 0]]),  # input bboxes
            (10, 10, 10, 10),  # (pad_top, pad_bottom, pad_left, pad_right)
            np.array([[30, 30, 90, 90, 0]]),
        ),
    ],
)
def test_pad_bboxes_constant_border(image_shape, bboxes, pad_params, expected_bboxes):
    pad_top, pad_bottom, pad_left, pad_right = pad_params

    result = fgeometric.pad_bboxes(
        bboxes,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        border_mode=cv2.BORDER_CONSTANT,
        image_shape=image_shape[:2],
    )

    np.testing.assert_array_almost_equal(result, expected_bboxes, decimal=1)


@pytest.mark.parametrize(
    "bboxes, expected",
    [
        (
            np.array([[0.1, 0.2, 0.3, 0.4]]),
            np.array([[0.1, 0.6, 0.3, 0.8]]),
        ),
        (
            np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
            np.array([[0.1, 0.6, 0.3, 0.8], [0.5, 0.2, 0.7, 0.4]]),
        ),
        (
            np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.6, 0.7, 0.8, 0.9]]),
            np.array([[0.1, 0.6, 0.3, 0.8, 0.5], [0.5, 0.2, 0.7, 0.4, 0.9]]),
        ),
        (
            np.array([[0, 0, 1, 1]]),
            np.array([[0, 0, 1, 1]]),
        ),
        (
            np.array([]),
            np.array([]),
        ),
    ],
)
def test_bboxes_vflip(bboxes, expected):
    flipped_bboxes = fgeometric.bboxes_vflip(bboxes, bbox_type="hbb")
    np.testing.assert_allclose(flipped_bboxes, expected, rtol=1e-5)


def test_bboxes_vflip_preserves_shape():
    bboxes = np.random.rand(10, 6)  # 10 bboxes with 2 extra columns
    flipped_bboxes = fgeometric.bboxes_vflip(bboxes, bbox_type="hbb")
    assert flipped_bboxes.shape == bboxes.shape


def test_bboxes_vflip_inplace():
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4]])
    original_bboxes = bboxes.copy()
    flipped_bboxes = fgeometric.bboxes_vflip(bboxes, bbox_type="hbb")
    assert not np.array_equal(flipped_bboxes, original_bboxes)
    np.testing.assert_array_equal(bboxes, original_bboxes)


@pytest.mark.parametrize(
    "bboxes, expected",
    [
        (
            np.array([[0.1, 0.2, 0.3, 0.4]]),
            np.array([[0.7, 0.2, 0.9, 0.4]]),
        ),
        (
            np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
            np.array([[0.7, 0.2, 0.9, 0.4], [0.3, 0.6, 0.5, 0.8]]),
        ),
        (
            np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.6, 0.7, 0.8, 0.9]]),
            np.array([[0.7, 0.2, 0.9, 0.4, 0.5], [0.3, 0.6, 0.5, 0.8, 0.9]]),
        ),
        (
            np.array([[0, 0, 1, 1]]),
            np.array([[0, 0, 1, 1]]),
        ),
        (
            np.array([]),
            np.array([]),
        ),
    ],
)
def test_bboxes_hflip(bboxes, expected):
    flipped_bboxes = fgeometric.bboxes_hflip(bboxes, bbox_type="hbb")
    np.testing.assert_allclose(flipped_bboxes, expected, rtol=1e-5)


def test_bboxes_hflip_preserves_shape():
    bboxes = np.random.rand(10, 6)  # 10 bboxes with 2 extra columns
    flipped_bboxes = fgeometric.bboxes_hflip(bboxes, bbox_type="hbb")
    assert flipped_bboxes.shape == bboxes.shape


def test_bboxes_hflip_inplace():
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4]])
    original_bboxes = bboxes.copy()
    flipped_bboxes = fgeometric.bboxes_hflip(bboxes, bbox_type="hbb")
    assert not np.array_equal(flipped_bboxes, original_bboxes)
    np.testing.assert_array_equal(bboxes, original_bboxes)  # Original array should not be modified


def test_bboxes_hflip_symmetry():
    bboxes = np.random.rand(5, 4)
    flipped_once = fgeometric.bboxes_hflip(bboxes, bbox_type="hbb")
    flipped_twice = fgeometric.bboxes_hflip(flipped_once, bbox_type="hbb")
    np.testing.assert_allclose(bboxes, flipped_twice, rtol=1e-5)


def test_bboxes_hflip_extreme_values():
    bboxes = np.array([[0, 0, 1, 1], [0.1, 0.1, 0.9, 0.9]])
    expected = np.array([[0, 0, 1, 1], [0.1, 0.1, 0.9, 0.9]])
    flipped_bboxes = fgeometric.bboxes_hflip(bboxes, bbox_type="hbb")
    np.testing.assert_allclose(flipped_bboxes, expected, rtol=1e-5)


@pytest.mark.parametrize(
    "bboxes, crop_coords, image_shape, expected_bboxes",
    [
        # Test case 1: Single bbox, partial crop
        (
            np.array([[0.1, 0.1, 0.6, 0.6]]),
            (50, 50, 150, 150),
            (200, 200),
            np.array([[-0.3, -0.3, 0.7, 0.7]]),
        ),
        # Test case 2: Multiple bboxes, some outside crop
        (
            np.array(
                [
                    [0.1, 0.1, 0.3, 0.3],
                    [0.4, 0.4, 0.8, 0.8],
                    [0.7, 0.7, 0.9, 0.9],
                ],
            ),
            (100, 100, 180, 180),
            (200, 200),
            np.array(
                [[-1.0, -1.0, -0.5, -0.5], [-0.25, -0.25, 0.75, 0.75], [0.5, 0.5, 1.0, 1.0]],
            ),
        ),
        # Test case 3: Bbox with additional columns
        (
            np.array([[0.2, 0.2, 0.7, 0.7, 1, 2, 3]]),
            (40, 40, 160, 160),
            (200, 200),
            np.array([[4.967054e-09, 4.967054e-09, 8.333333e-01, 8.333333e-01, 1.000000e00, 2.000000e00, 3.000000e00]]),
        ),
    ],
)
def test_crop_bboxes_by_coords(bboxes, crop_coords, image_shape, expected_bboxes):
    result = crop_bboxes_by_coords(bboxes, crop_coords, image_shape)
    np.testing.assert_array_almost_equal(result, expected_bboxes, decimal=6)


def test_crop_bboxes_by_coords_empty_input():
    result = crop_bboxes_by_coords(np.array([]), (50, 50, 150, 150), (200, 200))
    assert result.size == 0


@pytest.mark.parametrize("count", [8, 9])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_crop_bboxes_by_coords_preserves_payload(count: int, dtype: type) -> None:
    # A 64 x 32 crop starting at (3, 5) keeps the same signed overhangs
    # on both sides of the small-batch cutoff.
    rows = np.tile(np.array([0, 1 / 8, 1 / 2, 3 / 8, 15, 0], dtype=dtype), (count, 1))
    rows[:, 5] = np.arange(count)
    boxes = rows[::-1]
    boxes.flags.writeable = False
    result = crop_bboxes_by_coords(boxes, (3, 5, 67, 37), (128, 256))
    expected = boxes.copy()
    expected[:, :4] = [-3 / 64, 11 / 32, 125 / 64, 43 / 32]
    np.testing.assert_array_equal(result, expected, strict=True)
    assert result.flags.writeable
    assert not np.shares_memory(boxes, result)


@pytest.mark.parametrize("columns", [1, 2, 3])
def test_crop_bboxes_by_coords_requires_four_columns(columns: int) -> None:
    with pytest.raises(IndexError):
        crop_bboxes_by_coords(np.ones((2, columns), dtype=np.float32), (0, 1, 64, 65), (128, 64))


def test_bboxes_rot90():
    bboxes = np.array([[0.1, 0.2, 0.3, 0.4]])

    np.testing.assert_array_almost_equal(fgeometric.bboxes_rot90(bboxes, "e", bbox_type="hbb")[0], (0.1, 0.2, 0.3, 0.4))
    np.testing.assert_array_almost_equal(
        fgeometric.bboxes_rot90(bboxes, "r90", bbox_type="hbb")[0],
        (0.2, 0.7, 0.4, 0.9),
    )
    np.testing.assert_array_almost_equal(
        fgeometric.bboxes_rot90(bboxes, "r180", bbox_type="hbb")[0],
        (0.7, 0.6, 0.9, 0.8),
    )
    np.testing.assert_array_almost_equal(
        fgeometric.bboxes_rot90(bboxes, "r270", bbox_type="hbb")[0],
        (0.6, 0.1, 0.8, 0.3),
    )


def test_bboxes_transpose():
    bboxes = np.array([[0.7, 0.1, 0.8, 0.4]])
    np.testing.assert_allclose(
        fgeometric.bboxes_transpose(bboxes, bbox_type="hbb"),
        [(0.1, 0.7, 0.4, 0.8)],
        rtol=1e-5,
        atol=1e-8,
        equal_nan=False,
    )
    rot90 = fgeometric.bboxes_rot90(bboxes, "r180", bbox_type="hbb")
    reflected_anti_diagonal = fgeometric.bboxes_transpose(rot90, bbox_type="hbb")
    np.testing.assert_allclose(reflected_anti_diagonal, [(0.6, 0.2, 0.9, 0.3)], rtol=1e-5, atol=1e-8, equal_nan=False)


@pytest.mark.parametrize(
    "bbox, group_member, expected",
    [
        ((0.05, 0.1, 0.55, 0.6), "e", (0.05, 0.1, 0.55, 0.6)),  # Identity
        ((0.05, 0.1, 0.55, 0.6), "r90", (0.1, 0.45, 0.6, 0.95)),  # Rotate 90 degrees CCW
        ((0.05, 0.1, 0.55, 0.6), "r180", (0.45, 0.4, 0.95, 0.9)),  # Rotate 180 degrees
        ((0.05, 0.1, 0.55, 0.6), "r270", (0.4, 0.05, 0.9, 0.55)),  # Rotate 270 degrees CCW
        ((0.05, 0.1, 0.55, 0.6), "v", (0.05, 0.4, 0.55, 0.9)),  # Vertical flip
        ((0.05, 0.1, 0.55, 0.6), "t", (0.1, 0.05, 0.6, 0.55)),  # Transpose around main diagonal
        ((0.05, 0.1, 0.55, 0.6), "h", (0.45, 0.1, 0.95, 0.6)),  # Horizontal flip
        ((0.05, 0.1, 0.55, 0.6), "hvt", (1 - 0.6, 1 - 0.55, 1 - 0.1, 1 - 0.05)),  # Transpose around second diagonal
    ],
)
def test_bbox_d4(bbox, group_member, expected):
    bboxes = np.array([bbox])
    result = fgeometric.bboxes_d4(bboxes, group_member, bbox_type="hbb")[0]
    np.testing.assert_array_almost_equal(result, expected)


@pytest.mark.parametrize(
    "group_member, fn",
    [
        ("r90", lambda b: fgeometric.bboxes_rot90(b, "r90", bbox_type="obb")),
        ("r180", lambda b: fgeometric.bboxes_rot90(b, "r180", bbox_type="obb")),
        ("r270", lambda b: fgeometric.bboxes_rot90(b, "r270", bbox_type="obb")),
        ("h", lambda b: fgeometric.bboxes_hflip(b, bbox_type="obb")),
        ("v", lambda b: fgeometric.bboxes_vflip(b, bbox_type="obb")),
        ("t", lambda b: fgeometric.bboxes_transpose(b, bbox_type="obb")),
    ],
)
def test_bbox_d4_obb_matches_primitives(group_member, fn):
    bboxes = np.array([[0.1, 0.2, 0.4, 0.6, 25.0, 9.0]], dtype=np.float32)
    via_d4 = fgeometric.bboxes_d4(bboxes, group_member, bbox_type="obb")
    expected = fn(bboxes)
    np.testing.assert_allclose(via_d4, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "bbox_format, bbox, expected",
    [
        ("coco", [[1.0, 1.0, 0.75, 0.75]], [[1.0, 1.0, 0.75, 0.75]]),
        ("coco", [[1.0, 1.0, 1e-3, 1e-3]], [[1.0, 1.0, 1e-3, 1e-3]]),
        ("yolo", [[0.25, 0.25, 0.1875, 0.1875]], [[0.25, 0.25, 0.1875, 0.1875]]),
        ("yolo", [[0.25, 0.25, 1e-3, 1e-3]], [[0.25, 0.25, 1e-3, 1e-3]]),
        ("yolo", [[0.1, 0.2, 1e-3, 1e-3]], [[0.1, 0.2, 1e-3, 1e-3]]),
        ("pascal_voc", [[1, 1, 2, 2]], [[1, 1, 2, 2]]),
        ("pascal_voc", [[1, 1, 1.004, 1.004]], [[1, 1, 1.004, 1.004]]),
        ("cxcywh", [[2, 2, 3, 3]], [[2, 2, 3, 3]]),
    ],
)
def test_small_bbox(bbox_format, bbox, expected):
    transform = A.Compose(
        [A.NoOp()],
        bbox_params=A.BboxParams(coord_format=bbox_format, label_fields=["category_id"]),
        strict=True,
    )
    transformed = transform(
        image=np.zeros((4, 4, 3), dtype=np.uint8),
        bboxes=np.array(bbox, dtype=np.float32),
        category_id=[1] * len(bbox),
    )

    np.testing.assert_array_almost_equal(transformed["bboxes"], expected)


@pytest.mark.parametrize(
    "bbox_format, bboxes, expected",
    [
        ("coco", np.array([[0.1, 0.2, 1e-3, 1e-3]]), np.array([[0.1, 0.2, 1e-3, 1e-3]])),
        ("yolo", np.array([[0.1, 0.2, 1e-3, 1e-3]]), np.array([[0.1, 0.2, 1e-3, 1e-3]])),
        ("pascal_voc", np.array([[1, 1, 1.001, 1.001]]), np.array([[1, 1, 1.001, 1.001]])),
        ("cxcywh", np.array([[50, 50, 1, 1]]), np.array([[50, 50, 1, 1]])),
    ],
)
def test_very_small_bbox(bbox_format, bboxes, expected):
    transform = A.Compose(
        [A.NoOp()],
        bbox_params=A.BboxParams(coord_format=bbox_format, label_fields=["category_id"]),
        strict=True,
    )

    categories = [1]

    transformed = transform(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bboxes=bboxes,
        category_id=categories,
    )

    np.testing.assert_allclose(transformed["bboxes"], expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_almost_equal(transformed["category_id"], categories)


@pytest.mark.parametrize(
    "masks, expected_bboxes",
    [
        # Original 3D test cases
        (np.array([[[0, 1, 1], [1, 1, 0], [0, 1, 0]]]), np.array([[0, 0, 3, 3]])),
        (np.array([[[1, 1], [1, 1]], [[0, 1], [1, 0]]]), np.array([[0, 0, 2, 2], [0, 0, 2, 2]])),
        (np.array([[[0, 0], [0, 0]], [[1, 0], [0, 0]]]), np.array([[-1, -1, -1, -1], [0, 0, 1, 1]])),
        # New 2D test cases
        (np.array([[0, 1, 1], [1, 1, 0], [0, 1, 0]]), np.array([[0, 0, 3, 3]])),
        (np.array([[1, 1], [1, 1]]), np.array([[0, 0, 2, 2]])),
        (np.array([[0, 0], [0, 0]]), np.array([[-1, -1, -1, -1]])),
        (np.array([[1, 0], [0, 0]]), np.array([[0, 0, 1, 1]])),
        (np.array([[0, 1], [0, 1]]), np.array([[1, 0, 2, 2]])),
    ],
)
def test_bboxes_from_masks(masks, expected_bboxes):
    result = bboxes_from_masks(masks)
    np.testing.assert_array_equal(result, expected_bboxes)


@pytest.mark.parametrize(
    "bboxes, img_shape, expected_masks",
    [
        (np.array([[0, 0, 2, 2]]), (3, 3), np.array([[[1, 1, 0], [1, 1, 0], [0, 0, 0]]])),
        (
            np.array([[1, 1, 3, 3], [0, 0, 2, 2]]),
            (4, 4),
            np.array(
                [
                    [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                    [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                ],
            ),
        ),
    ],
)
def test_masks_from_bboxes(bboxes, img_shape, expected_masks):
    result = masks_from_bboxes(bboxes, img_shape)
    np.testing.assert_array_equal(result, expected_masks)


@pytest.mark.parametrize(
    "original_masks",
    [
        np.array([[[0, 1, 1], [1, 1, 0], [0, 1, 0]]]),
        np.array([[[1, 1, 1], [1, 1, 1]], [[0, 1, 0], [1, 1, 1]]]),
        np.array([[[0, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, 0, 0]]]),
    ],
)
def test_inverse_relationship(original_masks):
    img_shape = original_masks.shape[1:]
    bboxes = bboxes_from_masks(original_masks)
    reconstructed_masks = masks_from_bboxes(bboxes, img_shape)

    for original, reconstructed in zip(original_masks, reconstructed_masks, strict=False):
        # Check if the reconstructed mask fully contains the original mask
        assert np.all(original <= reconstructed)

        # Check if the bounding box of the reconstructed mask matches the original bounding box
        original_bbox = bboxes_from_masks(original[np.newaxis, ...])[0]
        reconstructed_bbox = bboxes_from_masks(reconstructed[np.newaxis, ...])[0]
        np.testing.assert_array_equal(original_bbox, reconstructed_bbox)


def test_bboxes_from_masks_preserves_input():
    original_masks = np.array([[[0, 1, 1], [1, 1, 0], [0, 1, 0]]])
    original_masks_copy = original_masks.copy()
    bboxes_from_masks(original_masks)
    np.testing.assert_array_equal(original_masks, original_masks_copy)


def test_masks_from_bboxes_output_type():
    bboxes = np.array([[0, 0, 2, 2]])
    img_shape = (3, 3)
    result = masks_from_bboxes(bboxes, img_shape)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8


def test_bboxes_from_masks_output_type():
    masks = np.array([[[0, 1, 1], [1, 1, 0], [0, 1, 0]]])
    result = bboxes_from_masks(masks)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int32


def test_bboxes_morphology_dilates_each_bbox_mask_independently():
    bboxes = np.array(
        [
            [2, 2, 4, 4, 137],
            [5, 5, 7, 7, 138],
        ],
        dtype=np.float32,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    result = fgeometric.bboxes_morphology(
        bboxes,
        kernel,
        operation="dilation",
        image_shape=(10, 10),
        bbox_type="hbb",
    )

    expected = np.array(
        [
            [1, 1, 5, 5, 137],
            [4, 4, 8, 8, 138],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(result, expected)


def test_random_resized_crop():
    transform = A.Compose(
        [
            A.RandomResizedCrop((100, 100), scale=(0.01, 0.1), ratio=(1, 1)),
        ],
        bbox_params=A.BboxParams(
            coord_format="coco",
            label_fields=["label"],
        ),
        strict=True,
    )
    boxes = [[10, 10, 20, 20], [5, 5, 10, 10], [450, 450, 5, 5], [250, 250, 5, 5]]
    labels = [1, 2, 3, 4]
    res = transform(
        image=np.zeros((500, 500, 3), dtype="uint8"), bboxes=np.array(boxes, dtype=np.float32), label=labels
    )
    assert len(res["bboxes"]) == len(res["label"])


@pytest.mark.parametrize(
    ["bboxes", "map_x", "map_y", "image_shape", "expected"],
    [
        # Test case 1: Identity mapping (no distortion)
        (
            np.array([[10, 20, 30, 40]]),  # single bbox
            np.tile(np.arange(100), (100, 1)),  # identity map_x
            np.tile(np.arange(100).reshape(-1, 1), (1, 100)),  # identity map_y
            (100, 100),
            np.array([[10, 20, 30, 40]]),
        ),
        # Test case 2: Simple translation
        (
            np.array([[10, 20, 30, 40]]),
            np.tile(np.arange(100) - 5, (100, 1)),  # shift right by 5
            np.tile(np.arange(100).reshape(-1, 1) - 5, (1, 100)),  # shift down by 5
            (100, 100),
            np.array([[15, 25, 35, 45]]),
        ),
        # Test case 3: Multiple bboxes with additional attributes
        (
            np.array(
                [
                    [10, 20, 30, 40, 1],  # bbox with class label
                    [50, 60, 70, 80, 2],
                ],
            ),
            np.tile(np.arange(100), (100, 1)),  # identity map_x
            np.tile(np.arange(100).reshape(-1, 1), (1, 100)),  # identity map_y
            (100, 100),
            np.array(
                [
                    [10, 20, 30, 40, 1],
                    [50, 60, 70, 80, 2],
                ],
            ),
        ),
        # Test case 4: Boundary conditions
        (
            np.array([[0, 0, 10, 10]]),  # bbox at image corner
            np.tile(np.arange(100), (100, 1)),
            np.tile(np.arange(100).reshape(-1, 1), (1, 100)),
            (100, 100),
            np.array([[0, 0, 10, 10]]),
        ),
        # Test case 5: Empty array
        (
            np.zeros((0, 4)),  # empty bbox array
            np.tile(np.arange(100), (100, 1)),
            np.tile(np.arange(100).reshape(-1, 1), (1, 100)),
            (100, 100),
            np.zeros((0, 4)),
        ),
    ],
)
def test_distortion_bboxes(bboxes, map_x, map_y, image_shape, expected):
    result = fgeometric.remap_bboxes(bboxes, map_x, map_y, image_shape, bbox_type="hbb")
    np.testing.assert_array_almost_equal(result, expected)


def test_distortion_bboxes_complex_distortion():
    # Test with a more complex distortion pattern
    bboxes = np.array([[25, 25, 75, 75]])  # center box
    image_shape = (100, 100)

    # Create a radial distortion pattern
    y, x = np.mgrid[0:100, 0:100]
    c_x, c_y = 50, 50  # distortion center
    r = np.sqrt((x - c_x) ** 2 + (y - c_y) ** 2)
    factor = 1 + r / 100  # increasing distortion with radius

    map_x = x + (x - c_x) / factor
    map_y = y + (y - c_y) / factor

    result = fgeometric.remap_bboxes(bboxes, map_x, map_y, image_shape, bbox_type="hbb")

    # Check that the result is different from input but still valid
    assert not np.array_equal(result, bboxes)
    assert np.all(result >= 0)
    assert np.all(result[:, [0, 2]] <= image_shape[1])  # x coordinates
    assert np.all(result[:, [1, 3]] <= image_shape[0])  # y coordinates
    assert np.all(result[:, [0, 1]] <= result[:, [2, 3]])  # min <= max


def test_bboxes_grid_shuffle_basic():
    """Test basic functionality of bboxes_grid_shuffle."""
    # Create a simple test case with one bbox covering a 2x2 grid
    image_shape = (100, 100)
    bboxes = np.array([[25, 25, 75, 75]])  # Single bbox in the middle
    tiles = np.array(
        [
            [0, 0, 50, 50],  # top-left
            [0, 50, 50, 100],  # top-right
            [50, 0, 100, 50],  # bottom-left
            [50, 50, 100, 100],  # bottom-right
        ],
    )
    mapping = [3, 2, 1, 0]  # Rotate tiles counter-clockwise

    result = bboxes_grid_shuffle(bboxes, tiles, mapping, image_shape, None, None, bbox_type="hbb")

    assert len(result) > 0  # Should have at least one bbox
    assert result.shape[1] == 4  # Each bbox should have 4 coordinates
    assert (
        np.all(result >= 0)
        and np.all(result[:, [0, 2]] <= image_shape[1])
        and np.all(result[:, [1, 3]] <= image_shape[0])
    )
    assert np.all(result[:, 0] < result[:, 2]) and np.all(result[:, 1] < result[:, 3])


def test_bboxes_grid_shuffle_with_min_area():
    """Test bboxes_grid_shuffle with min_area filter."""
    image_shape = (100, 100)
    bboxes = np.array([[10, 10, 30, 30], [0, 0, 60, 60]])
    tiles = np.array(
        [
            [0, 0, 50, 50],
            [0, 50, 50, 100],
            [50, 0, 100, 50],
            [50, 50, 100, 100],
        ],
    )
    mapping = [3, 2, 1, 0]
    min_area = 2500
    result = bboxes_grid_shuffle(bboxes, tiles, mapping, image_shape, min_area, None, bbox_type="hbb")
    assert len(result) == 1


def test_bboxes_grid_shuffle_with_min_visibility():
    """Test bboxes_grid_shuffle with min_visibility filter."""
    image_shape = (100, 100)
    # Create a bbox that crosses tile boundaries
    bboxes = np.array([[20, 20, 80, 80]])  # Center box crossing all four tiles
    tiles = np.array(
        [
            [0, 0, 50, 50],
            [0, 50, 50, 100],
            [50, 0, 100, 50],
            [50, 50, 100, 100],
        ],
    )
    # Move diagonal tiles to opposite corners to split the bbox
    mapping = [3, 1, 2, 0]  # This will definitely split the bbox
    min_visibility = 0.6  # Each component should be less than 60% of original

    result = bboxes_grid_shuffle(bboxes, tiles, mapping, image_shape, None, min_visibility, bbox_type="hbb")

    assert len(result) == 0  # All components should be filtered out due to low visibility


def test_bboxes_grid_shuffle_with_extra_fields():
    """Test bboxes_grid_shuffle with additional bbox fields."""
    image_shape = (100, 100)
    bboxes = np.array([[25, 25, 75, 75, 1, 0.9]])  # bbox with class_id and score
    tiles = np.array(
        [
            [0, 0, 50, 50],
            [0, 50, 50, 100],
            [50, 0, 100, 50],
            [50, 50, 100, 100],
        ],
    )
    mapping = [3, 2, 1, 0]

    result = fgeometric.bboxes_grid_shuffle(bboxes, tiles, mapping, image_shape, None, None, bbox_type="hbb")

    assert result.shape[1] == 6  # Should preserve extra fields
    np.testing.assert_array_equal(result[:, 4:], np.broadcast_to([1, 0.9], result[:, 4:].shape))


def test_bboxes_grid_shuffle_empty_input():
    """Test bboxes_grid_shuffle with empty input."""
    image_shape = (100, 100)
    bboxes = np.zeros((0, 4))
    tiles = np.array(
        [
            [0, 0, 50, 50],
            [0, 50, 50, 100],
            [50, 0, 100, 50],
            [50, 50, 100, 100],
        ],
    )
    mapping = [3, 2, 1, 0]

    result = fgeometric.bboxes_grid_shuffle(bboxes, tiles, mapping, image_shape, None, None, bbox_type="hbb")

    assert len(result) == 0
    assert result.shape[1] == 4


def test_bboxes_grid_shuffle_multiple_components():
    """Test bboxes_grid_shuffle when bbox splits into multiple components."""
    image_shape = (100, 100)
    # Create a bbox that crosses tile boundaries
    bboxes = np.array([[20, 20, 80, 80]])  # Center box crossing all four tiles
    tiles = np.array(
        [
            [0, 0, 50, 50],
            [0, 50, 50, 100],
            [50, 0, 100, 50],
            [50, 50, 100, 100],
        ],
    )
    # Move diagonal tiles to opposite corners to split the bbox
    mapping = [3, 1, 2, 0]  # This will definitely split the bbox

    result = bboxes_grid_shuffle(bboxes, tiles, mapping, image_shape, None, None, bbox_type="hbb")

    assert len(result) > 1  # Should split into multiple components
    assert np.all(result >= 0)  # All coordinates should be valid
    assert np.all(result[:, [0, 2]] <= image_shape[1])  # x coordinates within image width
    assert np.all(result[:, [1, 3]] <= image_shape[0])  # y coordinates within image height


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "name": "single_bbox",
            "bboxes": np.array([[10, 20, 30, 40]]),
            "image_shape": (100, 100),
            "expected_mask_shape": (100, 100, 1),
            "expected_nonzero": [(20, 10, 0), (20, 30, 0), (40, 10, 0), (40, 30, 0)],  # y, x, channel
        },
        {
            "name": "multiple_bboxes",
            "bboxes": np.array(
                [
                    [10, 20, 30, 40],
                    [50, 60, 70, 80],
                ],
            ),
            "image_shape": (100, 100),
            "expected_mask_shape": (100, 100, 2),
            "expected_nonzero": [(20, 10, 0), (60, 50, 1)],  # y, x, channel
        },
        {
            "name": "bbox_with_extra_fields",
            "bboxes": np.array([[10, 20, 30, 40, 1, 0.8]]),
            "image_shape": (100, 100),
            "expected_mask_shape": (100, 100, 1),
            "expected_nonzero": [(20, 10, 0)],
        },
        {
            "name": "bbox_at_edges",
            "bboxes": np.array([[0, 0, 99, 99]]),
            "image_shape": (100, 100),
            "expected_mask_shape": (100, 100, 1),
            "expected_nonzero": [(0, 0, 0), (99, 99, 0)],
        },
    ],
)
def test_bboxes_to_mask(test_case):
    bboxes = test_case["bboxes"]
    image_shape = test_case["image_shape"]
    expected_shape = test_case["expected_mask_shape"]
    expected_nonzero = test_case["expected_nonzero"]

    masks = bboxes_to_mask(bboxes, image_shape)

    assert masks.shape == expected_shape

    assert masks.dtype == np.uint8

    # Check if masks are binary
    assert np.all(np.isin(masks, [0, 1]))

    # Check specific points
    for y, x, c in expected_nonzero:
        assert masks[y, x, c] == 1, f"Expected 1 at position ({y}, {x}, {c})"


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "name": "single_mask",
            "masks": np.array(
                [  # (3, 3, 1) mask
                    [[0], [0], [0]],
                    [[0], [1], [0]],
                    [[0], [0], [0]],
                ],
                dtype=np.uint8,
            ),
            "original_bboxes": np.array([[0, 0, 2, 2]]),
            "expected_bboxes": np.array([[1, 1, 1, 1]]),
        },
        {
            "name": "multiple_masks",
            "masks": np.array(
                [  # (3, 3, 2) mask
                    [[0, 0], [0, 1], [0, 0]],
                    [[0, 1], [1, 1], [0, 1]],
                    [[0, 0], [0, 1], [0, 0]],
                ],
                dtype=np.uint8,
            ),
            "original_bboxes": np.array(
                [
                    [0, 0, 2, 2],
                    [0, 0, 2, 2],
                ],
            ),
            "expected_bboxes": np.array(
                [
                    [1, 1, 1, 1],
                    [0, 0, 2, 2],
                ],
            ),
        },
        {
            "name": "mask_with_extra_fields",
            "masks": np.array(
                [  # (3, 3, 1) mask
                    [[0], [0], [0]],
                    [[0], [1], [0]],
                    [[0], [0], [0]],
                ],
                dtype=np.uint8,
            ),
            "original_bboxes": np.array([[0, 0, 2, 2, 1, 0.8]]),
            "expected_bboxes": np.array([[1, 1, 1, 1, 1, 0.8]]),
        },
        {
            "name": "empty_mask",
            "masks": np.zeros((3, 3, 1), dtype=np.uint8),
            "original_bboxes": np.array([[10, 20, 30, 40]]),
            "expected_bboxes": np.array([[10, 20, 30, 40]]),  # Should preserve original bbox
        },
    ],
)
def test_mask_to_bboxes(test_case):
    masks = test_case["masks"]
    original_bboxes = test_case["original_bboxes"]
    expected_bboxes = test_case["expected_bboxes"]

    result = mask_to_bboxes(masks, original_bboxes, bbox_type="hbb")

    assert result.shape == expected_bboxes.shape
    np.testing.assert_array_equal(result, expected_bboxes)

    # Check extra fields preservation
    if original_bboxes.shape[1] > 4:
        np.testing.assert_array_equal(result[:, 4:], original_bboxes[:, 4:])


@pytest.mark.parametrize(
    "test_case",
    [
        pytest.param(
            {
                "name": "simple_square_obb",
                "masks": np.array(
                    [  # 5x5 mask with filled square
                        [[1], [1], [1], [1], [1]],
                        [[1], [1], [1], [1], [1]],
                        [[1], [1], [1], [1], [1]],
                        [[1], [1], [1], [1], [1]],
                        [[1], [1], [1], [1], [1]],
                    ],
                    dtype=np.uint8,
                ),
                "original_bboxes": np.array([[0, 0, 5, 5, 45]]),
            },
            id="simple_square_obb",
        ),
        pytest.param(
            {
                "name": "obb_with_labels",
                "masks": np.array(
                    [  # 5x5 mask
                        [[1], [1], [1], [0], [0]],
                        [[1], [1], [1], [0], [0]],
                        [[1], [1], [1], [0], [0]],
                        [[0], [0], [0], [0], [0]],
                        [[0], [0], [0], [0], [0]],
                    ],
                    dtype=np.uint8,
                ),
                "original_bboxes": np.array([[0, 0, 3, 3, 30, 1, 0.9]]),
            },
            id="obb_with_labels",
        ),
        pytest.param(
            {
                "name": "empty_mask_obb",
                "masks": np.zeros((5, 5, 1), dtype=np.uint8),
                "original_bboxes": np.array([[10, 20, 30, 40, 45]]),
            },
            id="empty_mask_obb",
        ),
    ],
)
@pytest.mark.obb
def test_mask_to_bboxes_obb(test_case):
    """Test mask_to_bboxes correctly handles OBB using cv2.minAreaRect."""
    masks = test_case["masks"]
    original_bboxes = test_case["original_bboxes"]

    result = mask_to_bboxes(masks, original_bboxes, bbox_type="obb")

    # Check shape - should have 5 values for OBB
    assert result.shape[1] >= 5, f"Expected at least 5 values for OBB, got {result.shape[1]}"

    # For non-empty masks, check bbox is valid
    if np.any(masks):
        # First 4 coords should form valid bbox
        assert result[0, 0] < result[0, 2], "x_min should be less than x_max"
        assert result[0, 1] < result[0, 3], "y_min should be less than y_max"
        # Angle should be present (5th value)
        assert result.shape[1] >= 5
    else:
        # Empty mask should preserve original coords
        np.testing.assert_array_equal(result[0, :5], original_bboxes[0, :5])

    # Check label preservation if present
    if original_bboxes.shape[1] > 5:
        assert result.shape[1] == original_bboxes.shape[1]
        np.testing.assert_array_equal(result[:, 5:], original_bboxes[:, 5:])


@pytest.mark.obb
def test_empty_bboxes_obb():
    """Test bboxes_to_mask and mask_to_bboxes with empty OBB input."""
    empty_bboxes = np.zeros((0, 5))
    image_shape = (100, 100)

    # Test bboxes_to_mask with empty OBB input
    masks = bboxes_to_mask(empty_bboxes, image_shape)
    assert masks.shape == (100, 100, 0)

    # Test mask_to_bboxes with empty OBB input
    result = mask_to_bboxes(masks, empty_bboxes, bbox_type="obb")
    assert result.shape == (0, 5)


@pytest.mark.obb
def test_mask_to_bboxes_obb_uses_corner_based_convention():
    """mask_to_bboxes OBB output round-trips through obb_to_polygons -> polygons_to_obb."""
    # Create mask from rotated OBB polygon
    image_shape = (100, 100)
    obb_px = np.array([30, 40, 70, 60, 25.0], dtype=np.float32)  # cx-w/2, cy-h/2, cx+w/2, cy+h/2, angle
    corners = obb_to_polygons(obb_px.reshape(1, -1))[0]
    mask = np.zeros((*image_shape, 1), dtype=np.uint8)
    pts = corners.astype(np.int32).reshape(1, -1, 2)
    cv2.fillPoly(mask, pts, 1)
    original_bboxes = np.array([[30, 40, 70, 60, 25.0]], dtype=np.float32)

    result = mask_to_bboxes(mask, original_bboxes, bbox_type="obb")

    # Angle in [-90, 90)
    assert -90 <= result[0, 4] < 90
    # Round-trip: result -> polygons -> polygons_to_obb -> polygons should match
    polys_in = obb_to_polygons(result)
    obb_rt = polygons_to_obb(polys_in)
    polys_out = obb_to_polygons(obb_rt)
    np.testing.assert_allclose(polygon_center(polys_in), polygon_center(polys_out), rtol=1e-5)
    np.testing.assert_allclose(polygon_area(polys_in), polygon_area(polys_out), rtol=1e-5)


@pytest.mark.obb
def test_convert_bboxes_cxcywh_obb_roundtrip():
    """Cxcywh OBB -> albumentations -> cxcywh -> albumentations preserves corners."""
    shape = (100, 200)
    # Albumentations internal (normalized)
    bboxes_alb = np.array([[0.2, 0.2, 0.6, 0.5, 30.0]], dtype=np.float32)
    corners_orig = obb_to_polygons(denormalize_bboxes(bboxes_alb, shape))

    cxcywh = convert_bboxes_from_albumentations(bboxes_alb, "cxcywh", shape, "obb")
    back_alb = convert_bboxes_to_albumentations(cxcywh, "cxcywh", shape, "obb")
    corners_back = obb_to_polygons(denormalize_bboxes(back_alb, shape))

    np.testing.assert_allclose(polygon_center(corners_orig), polygon_center(corners_back), rtol=1e-5)
    np.testing.assert_allclose(polygon_area(corners_orig), polygon_area(corners_back), rtol=1e-5)


def test_empty_bboxes():
    empty_bboxes = np.zeros((0, 4))
    image_shape = (100, 100)

    # Test bboxes_to_mask with empty input
    masks = bboxes_to_mask(empty_bboxes, image_shape)
    assert masks.shape == (100, 100, 0)

    # Test mask_to_bboxes with empty input
    result = mask_to_bboxes(masks, empty_bboxes, bbox_type="hbb")
    assert result.shape == (0, 4)


@pytest.mark.parametrize(
    "bbox_format, bboxes",
    [
        # Test with invalid bboxes that should raise error when filter_invalid_bboxes=False
        ("pascal_voc", [[10, 10, 5, 20]]),  # x_max < x_min
        ("pascal_voc", [[10, 10, 10, 5]]),  # y_max < y_min
        ("coco", [[10, 10, -5, 20]]),  # negative width
        ("coco", [[10, 10, 20, -5]]),  # negative height
        ("yolo", [[0.5, 0.5, -0.1, 0.2]]),  # negative width
        ("cxcywh", [[50, 50, -10, 40]]),  # negative width
    ],
)
def test_bbox_processor_invalid_no_filter(bbox_format, bboxes):
    """Test that BboxProcessor raises error on invalid bboxes when filter_invalid_bboxes=False."""
    params = BboxParams(coord_format=bbox_format, filter_invalid_bboxes=False)
    processor = BboxProcessor(params)

    data = {
        "image": np.zeros((100, 100, 3)),
        "bboxes": np.array(bboxes, dtype=np.float32),
    }

    # Should raise ValueError due to invalid bboxes
    with pytest.raises(ValueError):
        processor.preprocess(data)


@pytest.mark.parametrize(
    "bbox_format, bboxes, expected_bboxes",
    [
        # COCO format: [x_min, y_min, width, height]
        ("coco", [[10, 10, -5, 20], [10, 10, 20, 20]], [[10, 10, 20, 20]]),
        # Pascal VOC format: [x_min, y_min, x_max, y_max]
        ("pascal_voc", [[10, 10, 5, 20], [10, 10, 30, 30]], [[10, 10, 30, 30]]),
        # Albumentations format: normalized [x_min, y_min, x_max, y_max]
        ("albumentations", [[0.1, 0.1, 0.05, 0.2], [0.1, 0.1, 0.3, 0.3]], [[0.1, 0.1, 0.3, 0.3]]),
        # YOLO format: normalized [x_center, y_center, width, height]
        ("yolo", [[0.5, 0.5, -0.1, 0.2], [0.5, 0.5, 0.2, 0.2]], [[0.5, 0.5, 0.2, 0.2]]),
        # cxcywh format: [x_center, y_center, width, height] in pixels
        ("cxcywh", [[50, 50, -10, 40], [50, 50, 30, 40]], [[50, 50, 30, 40]]),
        # Test with empty bboxes array
        ("pascal_voc", np.empty((0, 4), dtype=np.float32), []),
        # Test with additional columns (labels)
        ("pascal_voc", [[10, 10, 5, 20, 1], [10, 10, 30, 30, 2]], [[10, 10, 30, 30, 2]]),
    ],
)
def test_bbox_processor_filter_invalid(bbox_format, bboxes, expected_bboxes):
    """Test that BboxProcessor correctly filters invalid bboxes when filter_invalid_bboxes=True."""
    params = BboxParams(coord_format=bbox_format, filter_invalid_bboxes=True)
    processor = BboxProcessor(params)

    data = {
        "image": np.zeros((100, 100, 3)),
        "bboxes": np.array(bboxes, dtype=np.float32),
    }

    # Preprocess data (this is where filtering should occur)
    processor.preprocess(data)

    # Convert filtered bboxes back to original format for comparison
    if bbox_format != "albumentations":
        data["bboxes"] = convert_bboxes_from_albumentations(
            data["bboxes"],
            bbox_format,
            (100, 100),
            "hbb",
        )

    # Check that invalid bboxes were filtered out
    assert len(data["bboxes"]) == len(expected_bboxes)
    if len(expected_bboxes) > 0:
        np.testing.assert_allclose(data["bboxes"], expected_bboxes)


def test_bbox_processor_clip_and_filter():
    """Test that BboxProcessor correctly handles both clipping and filtering."""
    params = BboxParams(
        coord_format="pascal_voc",
        filter_invalid_bboxes=True,
        clip_bboxes_on_input=True,
    )
    processor = BboxProcessor(params)

    # Create a bbox that extends beyond image boundaries and would be invalid
    # without clipping
    data = {
        "image": np.zeros((100, 100, 3)),
        "bboxes": np.array([[80, 80, 120, 120]], dtype=np.float32),  # Goes beyond image boundaries
    }

    processor.preprocess(data)

    # Convert back to pascal_voc format for comparison
    result = convert_bboxes_from_albumentations(
        data["bboxes"],
        "pascal_voc",
        (100, 100),
        "hbb",
    )

    # After clipping, the bbox should be valid and preserved
    expected = [[80, 80, 100, 100]]  # Clipped to image boundaries
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "bbox_type,clip_after_transform,bboxes,expected_count",
    [
        # OBB: invalid box should be filtered
        ("obb", True, [[0.1, 0.1, 0.05, 0.2, 0.0], [0.3, 0.3, 0.5, 0.5, 45.0]], 1),
        # OBB with clip_after_transform=False: should not clamp during filtering
        ("obb", False, [[0.3, 0.3, 0.5, 0.5, 45.0]], 1),
        # HBB with clip_after_transform=False: should not clamp during filtering
        ("hbb", False, [[0.1, 0.1, 0.05, 0.2], [0.3, 0.3, 0.5, 0.5]], 1),
    ],
)
def test_bbox_processor_filter_invalid_respects_params(bbox_type, clip_after_transform, bboxes, expected_count):
    """Test that filter_invalid_bboxes in check_and_convert respects bbox_type and clip_after_transform."""
    params = BboxParams(
        coord_format="albumentations",
        bbox_type=bbox_type,
        clip_after_transform=clip_after_transform,
        filter_invalid_bboxes=True,
    )
    processor = BboxProcessor(params)

    data = {
        "image": np.zeros((100, 100, 3)),
        "bboxes": np.array(bboxes, dtype=np.float32),
    }

    # This calls check_and_convert which should pass bbox_type and clip_after_transform to filter_bboxes
    processor.preprocess(data)

    assert len(data["bboxes"]) == expected_count


@pytest.mark.parametrize(
    ["bboxes", "classes", "scores", "format", "expected_bboxes", "expected_classes", "expected_scores", "clip"],
    [
        # YOLO format tests
        (
            np.array([[0.3, 0.4, 0.2, 0.3], [0.5, 0.6, 0.1, 0.2]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),
            np.array([0.9, 0.8], dtype=np.float32),
            "yolo",
            np.array([[0.3, 0.4, 0.2, 0.3], [0.5, 0.6, 0.1, 0.2]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),
            np.array([0.9, 0.8], dtype=np.float32),
            False,
        ),
        (
            np.array([[0.9, 0.8, 0.3, 0.3], [-0.1, 0.6, 0.3, 0.2]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),
            np.array([0.9, 0.8], dtype=np.float32),
            "yolo",
            np.array([[0.875, 0.8, 0.25, 0.3], [0.025, 0.6, 0.05, 0.2]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),
            np.array([0.9, 0.8], dtype=np.float32),
            True,
        ),
        # COCO format tests [x_min, y_min, width, height]
        (
            np.array([[10, 10, 20, 20], [30, 30, 40, 40]], dtype=np.float32),
            np.array([1, 2], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            "coco",
            np.array([[10, 10, 20, 20], [30, 30, 40, 40]], dtype=np.float32),
            np.array([1, 2], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            False,
        ),
        (
            np.array([[-10, -10, 30, 40], [90, 80, 30, 40]], dtype=np.float32),
            np.array([1, 2], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            "coco",
            np.array([[0, 0, 20, 30], [90, 80, 10, 20]], dtype=np.float32),
            np.array([1, 2], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            True,
        ),
        # Pascal VOC format tests [x_min, y_min, x_max, y_max]
        (
            np.array([[10, 10, 30, 30], [40, 40, 60, 60]], dtype=np.float32),
            np.array([1, 2], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            "pascal_voc",
            np.array([[10, 10, 30, 30], [40, 40, 60, 60]], dtype=np.float32),
            np.array([1, 2], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            False,
        ),
        (
            np.array([[-10, -10, 30, 30], [80, 80, 120, 120]], dtype=np.float32),
            np.array([4, 5], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            "pascal_voc",
            np.array([[0, 0, 30, 30], [80, 80, 100, 100]], dtype=np.float32),
            np.array([4, 5], dtype=np.int32),
            np.array([0.7, 0.8], dtype=np.float32),
            True,
        ),
        # Empty arrays tests for each format
        (
            np.zeros((0, 4), dtype=np.float32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            "yolo",
            np.zeros((0, 4), dtype=np.float32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            False,
        ),
        (
            np.zeros((0, 4), dtype=np.float32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            "coco",
            np.zeros((0, 4), dtype=np.float32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            False,
        ),
        (
            np.zeros((0, 4), dtype=np.float32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            "pascal_voc",
            np.zeros((0, 4), dtype=np.float32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            False,
        ),
        # Single bbox tests with high class id
        (
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([100], dtype=np.int32),
            np.array([0.95], dtype=np.float32),
            "yolo",
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([100], dtype=np.int32),
            np.array([0.95], dtype=np.float32),
            False,
        ),
        # Edge cases for each format
        (
            np.array([[0.999, 0.999, 0.002, 0.002]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.9], dtype=np.float32),
            "yolo",
            np.array([[0.999, 0.999, 0.002, 0.002]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.9], dtype=np.float32),
            False,
        ),
        (
            np.array([[98, 98, 4, 4]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.9], dtype=np.float32),
            "coco",
            np.array([[98, 98, 2, 2]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.9], dtype=np.float32),
            True,
        ),
        (
            np.array([[98, 98, 102, 102]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.9], dtype=np.float32),
            "pascal_voc",
            np.array([[98, 98, 100, 100]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.9], dtype=np.float32),
            True,
        ),
        (
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.95], dtype=np.float32),  # Single float in numpy array
            "yolo",
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.95], dtype=np.float32),  # Should preserve float32 type and value
            False,
        ),
        (
            np.array([[0.3, 0.4, 0.2, 0.3], [0.5, 0.6, 0.1, 0.2]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),
            np.array([0.8, 0.7], dtype=np.float64),  # Test float64 dtype
            "yolo",
            np.array([[0.3, 0.4, 0.2, 0.3], [0.5, 0.6, 0.1, 0.2]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),
            np.array([0.8, 0.7], dtype=np.float64),  # Should preserve float64 type
            False,
        ),
        (
            np.array([[10, 20, 30, 40]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.99999], dtype=np.float32),  # Test very high confidence
            "pascal_voc",
            np.array([[10, 20, 30, 40]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.99999], dtype=np.float32),  # Should preserve exact value
            False,
        ),
        (
            np.array([[10, 20, 30, 40]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.00001], dtype=np.float32),  # Test very low confidence
            "pascal_voc",
            np.array([[10, 20, 30, 40]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([0.00001], dtype=np.float32),  # Should preserve exact value
            False,
        ),
        # Test multiple label fields with different numpy dtypes
        (
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([1], dtype=np.int64),  # Test int64 class labels
            np.array([0.95], dtype=np.float16),  # Test float16 scores
            "yolo",
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([1], dtype=np.int64),  # Should preserve int64
            np.array([0.95], dtype=np.float16),  # Should preserve float16
            False,
        ),
        # Test case specifically for class ID clipping bug
        (
            np.array([[0.3, 0.8, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),  # Class IDs > 1
            np.array([0.9, 0.8], dtype=np.float32),
            "yolo",
            np.array([[0.3, 0.8, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32),
            np.array([2, 3], dtype=np.int32),  # Should remain [2, 3], not [1, 1]
            np.array([0.9, 0.8], dtype=np.float32),
            True,  # This is key - we want clip=True to test the bug
        ),
        # Additional test with higher class IDs
        (
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([10], dtype=np.int32),  # Higher class ID
            np.array([0.95], dtype=np.float32),
            "yolo",
            np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
            np.array([10], dtype=np.int32),  # Should remain 10, not 1
            np.array([0.95], dtype=np.float32),
            True,  # With clip=True
        ),
    ],
)
def test_compose_bbox_transform(
    bboxes,
    classes,
    scores,
    format,
    expected_bboxes,
    expected_classes,
    expected_scores,
    clip,
):
    """Test bbox transformations with various formats and configurations."""
    transform = A.Compose(
        [A.NoOp()],
        bbox_params=A.BboxParams(
            coord_format=format,
            label_fields=["classes", "scores"],
            clip_bboxes_on_input=clip,
        ),
        strict=True,
    )

    transformed = transform(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bboxes=bboxes,
        classes=classes,
        scores=scores,
    )

    if len(bboxes) > 0:
        np.testing.assert_array_almost_equal(np.array(transformed["bboxes"]), expected_bboxes, decimal=5)
        np.testing.assert_array_equal(np.array(transformed["classes"]), expected_classes)
        np.testing.assert_array_almost_equal(np.array(transformed["scores"]), expected_scores, decimal=5)

        if format == "yolo" and clip:
            assert np.all(np.array(transformed["bboxes"]) >= 0)
            assert np.all(np.array(transformed["bboxes"]) <= 1)
    else:
        assert len(transformed["bboxes"]) == 0
        assert len(transformed["classes"]) == 0
        assert len(transformed["scores"]) == 0


MAX_ACCEPT_RATIO_TEST_CASES = [
    # Normal aspect ratios (should pass)
    (
        np.array([[0.1, 0.1, 0.2, 0.2]], dtype=np.float32),  # 1:1 ratio
        (100, 100),
        2.0,
        np.array([[0.1, 0.1, 0.2, 0.2]], dtype=np.float32),
    ),
    # Too wide box (should be filtered)
    (
        np.array([[0.1, 0.1, 0.9, 0.2]], dtype=np.float32),  # 8:1 ratio
        (100, 100),
        2.0,
        np.zeros((0, 4), dtype=np.float32),
    ),
    # Too tall box (should be filtered)
    (
        np.array([[0.1, 0.1, 0.2, 0.9]], dtype=np.float32),  # 1:8 ratio
        (100, 100),
        2.0,
        np.zeros((0, 4), dtype=np.float32),
    ),
    # Multiple boxes with mixed ratios
    (
        np.array(
            [
                [0.1, 0.1, 0.2, 0.2],  # 1:1 ratio (keep)
                [0.3, 0.3, 0.9, 0.4],  # 6:1 ratio (filter)
                [0.5, 0.5, 0.6, 0.6],  # 1:1 ratio (keep)
            ],
            dtype=np.float32,
        ),
        (100, 100),
        2.0,
        np.array(
            [
                [0.1, 0.1, 0.2, 0.2],
                [0.5, 0.5, 0.6, 0.6],
            ],
            dtype=np.float32,
        ),
    ),
    # None max_ratio (should not filter)
    (
        np.array([[0.1, 0.1, 0.9, 0.2]], dtype=np.float32),
        (100, 100),
        None,
        np.array([[0.1, 0.1, 0.9, 0.2]], dtype=np.float32),
    ),
]


@pytest.mark.parametrize(
    ["bboxes", "shape", "max_accept_ratio", "expected"],
    MAX_ACCEPT_RATIO_TEST_CASES,
)
def test_filter_bboxes_aspect_ratio(bboxes, shape, max_accept_ratio, expected):
    filtered = filter_bboxes(bboxes, shape, "hbb", max_accept_ratio=max_accept_ratio)
    np.testing.assert_array_almost_equal(filtered, expected)


@pytest.mark.parametrize(
    ["bboxes", "shape", "max_accept_ratio", "expected"],
    MAX_ACCEPT_RATIO_TEST_CASES,
)
def test_bbox_processor_max_accept_ratio(bboxes, shape, max_accept_ratio, expected):
    data = {
        "image": np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
        "bboxes": bboxes,
    }

    params = BboxParams(
        coord_format="albumentations",
        max_accept_ratio=max_accept_ratio,
    )
    processor = BboxProcessor(params)

    # Preprocess
    processor.preprocess(data)

    # Postprocess
    processed_data = processor.postprocess(data)

    np.testing.assert_array_almost_equal(processed_data["bboxes"], expected, decimal=5)


@pytest.mark.parametrize(
    ["bboxes", "shape", "max_accept_ratio", "expected"],
    MAX_ACCEPT_RATIO_TEST_CASES,
)
def test_compose_with_max_accept_ratio(bboxes, shape, max_accept_ratio, expected):
    transform = A.Compose(
        [A.NoOp(p=1.0)],
        bbox_params=BboxParams(
            coord_format="albumentations",
            max_accept_ratio=max_accept_ratio,
            label_fields=[],
        ),
        strict=True,
    )

    data = {
        "image": np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
        "bboxes": bboxes,
    }
    result = transform(**data)

    np.testing.assert_array_almost_equal(result["bboxes"], expected, decimal=5)


@pytest.mark.parametrize(
    "bbox_format, bboxes, shape, max_accept_ratio, expected",
    [
        # COCO format: ratio 5:1 should be filtered
        (
            "coco",
            np.array([[10, 10, 50, 10]], dtype=np.float32),
            (100, 100),
            2.0,
            np.zeros((0, 4), dtype=np.float32),
        ),
        # Pascal VOC format: ratio 5:1 should be filtered
        (
            "pascal_voc",
            np.array([[10, 10, 60, 20]], dtype=np.float32),
            (100, 100),
            2.0,
            np.zeros((0, 4), dtype=np.float32),
        ),
        # YOLO = [x_center, y_center, width, height], normalized [0, 1].
        # (ratio 5:1 should be filtered)
        (
            "yolo",
            np.array([[0.5, 0.5, 0.5, 0.1]], dtype=np.float32),
            (100, 100),
            2.0,
            np.zeros((0, 4), dtype=np.float32),
        ),
        # Albumentations = [x_min, y_min, x_max, y_max], all normalized in [0, 1].
        # (ratio 5:1 should be filtered)
        (
            "albumentations",
            np.array([[0.1, 0.1, 0.6, 0.2]], dtype=np.float32),
            (100, 100),
            2.0,
            np.zeros((0, 4), dtype=np.float32),
        ),
    ],
)
def test_compose_max_accept_ratio_all_formats(bbox_format, bboxes, shape, max_accept_ratio, expected):
    transform = A.Compose(
        [A.NoOp(p=1.0)],
        bbox_params=BboxParams(
            coord_format=bbox_format,
            max_accept_ratio=max_accept_ratio,
            label_fields=[],
        ),
        strict=True,
    )

    data = {
        "image": np.zeros((shape[0], shape[1], 3), dtype=np.uint8),
        "bboxes": bboxes,
    }

    result = transform(**data)
    np.testing.assert_array_almost_equal(result["bboxes"], expected, decimal=5)


def test_resize_boxes_to_visible_area_removes_fully_covered_boxes():
    """Test that resize_boxes_to_visible_area removes boxes with zero visible area."""
    # Create bounding boxes with additional columns for encoded labels
    boxes = np.array(
        [
            [10, 10, 30, 30, 1, 2],  # Box 1 with encoded labels 1, 2 - will be fully covered
            [40, 40, 60, 60, 3, 4],  # Box 2 with encoded labels 3, 4 - will remain visible
        ],
        dtype=np.float32,
    )

    # Create a hole mask that completely covers the first box
    hole_mask = np.zeros((100, 100), dtype=np.uint8)
    hole_mask[10:30, 10:30] = 1  # Fully cover first box

    # Update boxes using the function
    updated_boxes = resize_boxes_to_visible_area(boxes, hole_mask)

    assert len(updated_boxes) == 1, "Should remove fully covered boxes"
    assert updated_boxes.shape == (1, 6), "Should preserve the shape with correct number of columns"

    # The remaining box should be the second one
    np.testing.assert_array_equal(updated_boxes[0, :4], boxes[1, :4], "Second box coordinates should be unchanged")
    assert updated_boxes[0, 4] == 3, "Second box should preserve first encoded label"
    assert updated_boxes[0, 5] == 4, "Second box should preserve second encoded label"


def test_resize_boxes_to_visible_area_with_partially_covered_boxes():
    """Test that resize_boxes_to_visible_area correctly handles partially covered boxes."""
    # Create bounding boxes with additional columns for encoded labels
    boxes = np.array(
        [
            [10, 10, 30, 30, 1, 2],  # Box that will be partially covered
        ],
        dtype=np.float32,
    )

    # Create a hole mask that covers the left half of the box
    hole_mask = np.zeros((100, 100), dtype=np.uint8)
    hole_mask[10:30, 10:20] = 1  # Cover left half of the box

    # Update boxes using the function
    updated_boxes = resize_boxes_to_visible_area(boxes, hole_mask)

    assert len(updated_boxes) == 1, "Should keep partially covered boxes"
    assert updated_boxes.shape == (1, 6), "Should preserve the shape with correct number of columns"
    assert updated_boxes[0, 0] > boxes[0, 0], "X min should increase (left part covered)"
    assert updated_boxes[0, 2] == boxes[0, 2], "X max should remain the same"
    assert updated_boxes[0, 4] == 1, "Should preserve first encoded label"
    assert updated_boxes[0, 5] == 2, "Should preserve second encoded label"


def test_resize_boxes_to_visible_area_with_all_boxes_covered():
    """Test that resize_boxes_to_visible_area returns empty array when all boxes are covered."""
    # Create bounding boxes with additional columns
    boxes = np.array(
        [
            [10, 10, 30, 30, 1, 2],  # Box that will be fully covered
        ],
        dtype=np.float32,
    )

    # Create a hole mask that completely covers the box
    hole_mask = np.zeros((100, 100), dtype=np.uint8)
    hole_mask[10:30, 10:30] = 1  # Fully cover the box

    # Update boxes using the function
    updated_boxes = resize_boxes_to_visible_area(boxes, hole_mask)

    assert len(updated_boxes) == 0, "Should return empty array when all boxes are covered"
    assert updated_boxes.shape == (0, 6), "Empty array should have correct shape with all columns"


def test_resize_boxes_to_visible_area_with_empty_input():
    """Test that resize_boxes_to_visible_area handles empty input correctly."""
    # Empty boxes array with correct shape (0 boxes, 6 columns)
    boxes = np.zeros((0, 6), dtype=np.float32)
    hole_mask = np.zeros((100, 100), dtype=np.uint8)

    # Update boxes using the function
    updated_boxes = resize_boxes_to_visible_area(boxes, hole_mask)

    assert len(updated_boxes) == 0, "Should return empty array"
    assert updated_boxes.shape == (0, 6), "Should preserve the shape with correct number of columns"


def test_clip_bboxes_geometry_hbb():
    """Test that clip_bboxes_geometry handles HBB correctly."""
    from albumentations.core.bbox_utils import clip_bboxes_geometry

    # Test HBB with out-of-bounds coordinates
    bboxes = np.array(
        [
            [0.2, 0.3, 1.2, 0.8],  # x_max out of bounds
            [-0.1, 0.2, 0.5, 0.6],  # x_min out of bounds
            [0.3, -0.1, 0.7, 0.5],  # y_min out of bounds
            [0.4, 0.5, 0.8, 1.3],  # y_max out of bounds
            [0.1, 0.1, 0.9, 0.9],  # completely inside, should not change
        ],
    )
    shape = (100, 100)
    bbox_type = "hbb"

    result = clip_bboxes_geometry(bboxes, shape, bbox_type)

    expected = np.array(
        [
            [0.2, 0.3, 1.0, 0.8],
            [0.0, 0.2, 0.5, 0.6],
            [0.3, 0.0, 0.7, 0.5],
            [0.4, 0.5, 0.8, 1.0],
            [0.1, 0.1, 0.9, 0.9],
        ],
    )

    np.testing.assert_array_almost_equal(result, expected, decimal=5)


def test_clip_bboxes_geometry_hbb_preserves_float32_dtype_and_input() -> None:
    """The internal HBB clipping path must not promote or mutate caller-owned boxes."""
    from albumentations.core.bbox_utils import clip_bboxes_geometry

    bboxes = np.array([[-0.2, 0.1, 1.2, 0.9, 137.0]], dtype=np.float32)
    original = bboxes.copy()

    result = clip_bboxes_geometry(bboxes, (100, 100), "hbb")

    assert result.dtype == np.float32
    np.testing.assert_array_equal(bboxes, original)
    np.testing.assert_array_equal(result, np.array([[0.0, 0.1, 1.0, 0.9, 137.0]], dtype=np.float32))


def test_compose_input_clipping_does_not_mutate_albumentations_boxes() -> None:
    """Input clipping owns its working copy even when the source format is already canonical."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bboxes = np.array([[-0.2, 0.1, 1.2, 0.9]], dtype=np.float32)
    original = bboxes.copy()
    transform = A.Compose(
        [A.NoOp(p=1.0)],
        bbox_params=A.BboxParams("albumentations", clip_bboxes_on_input=True),
    )

    result = transform(image=image, bboxes=bboxes)

    np.testing.assert_array_equal(bboxes, original)
    np.testing.assert_array_equal(result["bboxes"], np.array([[0.0, 0.1, 1.0, 0.9]], dtype=np.float32))


def test_check_each_transform_does_not_repeat_the_final_bbox_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last per-node filter is also the final filter for an unchanged root boundary."""
    calls = 0
    original_filter = BboxProcessor.filter_with_keep_mask

    def count_filter(
        processor: BboxProcessor,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal calls
        calls += 1
        return original_filter(processor, data, shape)

    monkeypatch.setattr(BboxProcessor, "filter_with_keep_mask", count_filter)
    transform = A.Compose(
        [A.NoOp(p=1.0)],
        bbox_params=A.BboxParams("pascal_voc", check_each_transform=True),
    )

    result = transform(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bboxes=np.array([[10, 10, 30, 30]], dtype=np.float32),
    )

    assert calls == 1
    np.testing.assert_allclose(result["bboxes"], np.array([[10, 10, 30, 30]], dtype=np.float32))


def test_clip_bboxes_geometry_obb_no_clipping():
    """Test that clip_bboxes_geometry handles OBB that doesn't need clipping."""
    from albumentations.core.bbox_utils import clip_bboxes_geometry

    # OBB completely inside bounds
    bboxes = np.array(
        [
            [0.3, 0.3, 0.7, 0.7, 45.0],
            [0.2, 0.4, 0.5, 0.6, 30.0],
        ],
    )
    shape = (100, 100)
    bbox_type = "obb"

    result = clip_bboxes_geometry(bboxes, shape, bbox_type)

    # Should return original bboxes unchanged
    np.testing.assert_array_almost_equal(result, bboxes, decimal=5)


def test_clip_bboxes_geometry_obb_with_clipping():
    """Test that clip_bboxes_geometry handles OBB that needs clipping."""
    from albumentations.core.bbox_utils import clip_bboxes_geometry

    # OBB with corners outside bounds
    bboxes = np.array(
        [
            [0.5, 0.5, 1.2, 0.8, 45.0],  # Some corners outside
            [0.3, 0.3, 0.7, 0.7, 30.0],  # Inside, should not be modified
            [-0.1, 0.4, 0.5, 0.6, 60.0],  # Some corners outside
        ],
    )
    shape = (100, 100)
    bbox_type = "obb"

    result = clip_bboxes_geometry(bboxes, shape, bbox_type)

    # First bbox should be clipped and angle reset to 0
    assert result[0, 4] == 0.0, "Clipped OBB should have angle=0"
    assert 0.0 <= result[0, 0] <= 1.0, "x_min should be in bounds"
    assert 0.0 <= result[0, 1] <= 1.0, "y_min should be in bounds"
    assert 0.0 <= result[0, 2] <= 1.0, "x_max should be in bounds"
    assert 0.0 <= result[0, 3] <= 1.0, "y_max should be in bounds"

    # Second bbox should remain unchanged
    np.testing.assert_array_almost_equal(result[1], bboxes[1], decimal=5)

    # Third bbox should be clipped and angle reset to 0
    assert result[2, 4] == 0.0, "Clipped OBB should have angle=0"
    assert 0.0 <= result[2, 0] <= 1.0, "x_min should be in bounds"
    assert 0.0 <= result[2, 1] <= 1.0, "y_min should be in bounds"
    assert 0.0 <= result[2, 2] <= 1.0, "x_max should be in bounds"
    assert 0.0 <= result[2, 3] <= 1.0, "y_max should be in bounds"


def test_clip_bboxes_geometry_obb_vectorization():
    """Test that clip_bboxes_geometry properly vectorizes OBB clipping."""
    from albumentations.core.bbox_utils import clip_bboxes_geometry

    # Multiple OBBs, some need clipping, some don't
    bboxes = np.array(
        [
            [0.5, 0.5, 1.5, 1.5, 45.0],  # Way outside
            [0.3, 0.3, 0.7, 0.7, 30.0],  # Inside
            [-0.5, 0.4, 0.5, 0.6, 60.0],  # Way outside on left
            [0.1, 0.1, 0.9, 0.9, 0.0],  # Inside
            [0.5, 0.5, 1.4, 1.2, 90.0],  # Partially outside (wider to ensure clipping)
        ],
    )
    shape = (100, 100)
    bbox_type = "obb"

    result = clip_bboxes_geometry(bboxes, shape, bbox_type)

    # Check that all results are valid
    assert result.shape == bboxes.shape, "Shape should be preserved"

    # Check clipped boxes have angle=0
    assert result[0, 4] == 0.0
    assert result[2, 4] == 0.0
    assert result[4, 4] == 0.0

    # Check non-clipped boxes remain unchanged
    np.testing.assert_array_almost_equal(result[1], bboxes[1], decimal=5)
    np.testing.assert_array_almost_equal(result[3], bboxes[3], decimal=5)

    # All coordinates should be in [0, 1]
    assert np.all(result[:, :4] >= 0.0) and np.all(result[:, :4] <= 1.0)


def test_clip_bboxes_geometry_obb_with_extra_columns():
    """Test that clip_bboxes_geometry preserves extra columns for OBB."""
    from albumentations.core.bbox_utils import clip_bboxes_geometry

    # OBB with extra columns (labels, scores, etc.)
    bboxes = np.array(
        [
            [0.5, 0.5, 1.2, 0.8, 45.0, 1.0, 2.0],  # Needs clipping + extra columns
            [0.3, 0.3, 0.7, 0.7, 30.0, 3.0, 4.0],  # Inside + extra columns
        ],
    )
    shape = (100, 100)
    bbox_type = "obb"

    result = clip_bboxes_geometry(bboxes, shape, bbox_type)

    assert result.shape == bboxes.shape

    assert result[0, 5] == 1.0
    assert result[0, 6] == 2.0
    assert result[1, 5] == 3.0
    assert result[1, 6] == 4.0


def test_clip_bboxes_geometry_obb_empty():
    """Test that clip_bboxes_geometry handles empty OBB array."""
    from albumentations.core.bbox_utils import clip_bboxes_geometry

    bboxes = np.zeros((0, 5), dtype=np.float32)
    shape = (100, 100)
    bbox_type = "obb"

    result = clip_bboxes_geometry(bboxes, shape, bbox_type)

    assert result.shape == (0, 5)
    assert result.dtype == np.float32


@pytest.mark.parametrize("border_mode", [cv2.BORDER_WRAP, cv2.BORDER_REFLECT_101])
@pytest.mark.parametrize(
    "transform_factory",
    [
        lambda mode: A.Affine(scale=(0.5, 0.5), border_mode=mode, p=1.0),
        lambda mode: A.Pad(padding=100, border_mode=mode, p=1.0),
    ],
)
def test_border_copies_are_labeled_for_wrap_and_reflect(border_mode, transform_factory):
    """Copies tiled into the border by wrap and reflect modes get a box and a keypoint each."""
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    transform = A.Compose(
        [transform_factory(border_mode)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        seed=137,
    )
    result = transform(
        image=image,
        bboxes=np.array([[50, 50, 150, 150]], dtype=np.float32),
        keypoints=np.array([[100, 100]], dtype=np.float32),
        labels=np.array(["a"]),
    )
    assert len(result["bboxes"]) > 1
    assert len(result["keypoints"]) > 1
    assert list(result["labels"]) == ["a"] * len(result["bboxes"])


@pytest.mark.parametrize(("bbox_type", "angle"), [("hbb", []), ("obb", [30])])
def test_wrap_copies_are_unflipped_tiles(bbox_type, angle):
    """Wrapped Pad copies are plain translations of the original box, unlike mirrored reflect copies."""
    transform = A.Compose(
        [A.Pad(padding=(200, 0, 0, 0), border_mode=cv2.BORDER_WRAP, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type=bbox_type, label_fields=["labels"]),
    )
    result = transform(
        image=np.zeros((100, 200, 3), dtype=np.uint8),
        bboxes=np.array([[60, 30, 100, 70, *angle]], dtype=np.float32),
        labels=np.array(["a"]),
    )
    boxes = result["bboxes"][np.argsort(result["bboxes"][:, 0])]
    np.testing.assert_allclose(boxes, [[60, 30, 100, 70, *angle], [260, 30, 300, 70, *angle]], rtol=1e-5)
    assert list(result["labels"]) == ["a", "a"]


@pytest.mark.parametrize("border_mode", [cv2.BORDER_WRAP, cv2.BORDER_REFLECT_101])
def test_zero_scale_affine_with_tiled_border_drops_annotations(border_mode):
    transform = A.Compose(
        [A.Affine(scale=(0.0, 0.0), border_mode=border_mode, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )
    result = transform(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bboxes=np.array([[10, 10, 50, 50]], dtype=np.float32),
        keypoints=np.array([[20, 20]], dtype=np.float32),
        labels=np.array(["a"]),
    )
    assert len(result["bboxes"]) == 0


_MINIMUM_CASES = ("default", "width", "height", "area", "joint")
_MINIMUM_ROWS = [[0, 0, 64, 64], [384, 384, 448, 448], [384, 384, 447, 447], [384, 384, 449, 449]]
_FRACTIONAL_START = 64 + 5 * 2**-17
_FRACTIONAL_EDGES = [13421781 * 2**-27, 13421776 * 2**-26]


def _minima(mode: str, width: float = 64, height: float = 64, area: float = 4096) -> dict[str, float]:
    return {
        "min_width": width if mode in ("width", "joint", "width-area") else 0,
        "min_height": height if mode in ("height", "joint", "height-area") else 0,
        "min_area": area if mode in ("area", "joint", "width-area", "height-area") else 0,
    }


def _assert_minimum_mask(
    coords: np.ndarray,
    ids: list[int],
    limits: dict[str, float],
    shape: tuple[int, int] = (640, 640),
    *,
    clip: bool = True,
    fmt: str = "albumentations",
    strided: bool = True,
) -> None:
    # Two payload columns on a read-only strided view expose writes and lost row alignment.
    step = 2 if strided else 1
    data = np.empty((len(coords), 6 * step), dtype=coords.dtype)[:, ::step]
    data[:, :4] = coords
    data[:, 4] = np.arange(1, len(data) + 1)
    data[:, 5] = 137 + data[:, 4]
    saved = data.copy()
    if strided:
        data.flags.writeable = False
    expected_mask = np.isin(saved[:, 4], ids)
    expected = saved[expected_mask]
    if clip:
        expected[:, :4] = np.clip(expected[:, :4], 0, 1)
    params = BboxParams(fmt, clip_after_transform=clip, **limits)
    rows, mask = filter_bboxes_with_mask(data, shape, bbox_type="hbb", clip_after_transform=clip, **limits)
    processed, processor_mask = BboxProcessor(params).filter_with_keep_mask(data, shape)
    for result_mask in (mask, processor_mask):
        assert result_mask.dtype == np.bool_
        np.testing.assert_array_equal(result_mask, expected_mask)
    for result in (rows, processed, filter_bboxes(data, shape, bbox_type="hbb", clip_after_transform=clip, **limits)):
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == (coords.dtype if ids else np.float32)
        assert not np.shares_memory(result, data)
    np.testing.assert_array_equal(data, saved)


def _assert_minimum_compose(
    boxes: np.ndarray,
    ids: list[int],
    limits: dict[str, float],
    *,
    fmt: str = "pascal_voc",
    shape: tuple[int, int] = (640, 640),
    clip: bool = True,
    clip_input: bool = False,
    each: bool = True,
    expected: np.ndarray | None = None,
    atol: float = 0,
    crop: tuple[int, int, int, int] | None = None,
) -> None:
    image = np.zeros((*shape, 3), dtype=np.uint8)
    labels = list(range(1, len(boxes) + 1))
    original = boxes.copy()

    def run(settings: dict[str, float]) -> dict:
        params = BboxParams(
            coord_format=fmt,
            label_fields=["ids"],
            check_each_transform=each,
            clip_bboxes_on_input=clip_input,
            clip_after_transform=clip,
            **settings,
        )
        transforms = [A.Crop(*crop, p=1)] if crop else [A.NoOp(p=1)]
        return Compose(transforms, bbox_params=params, seed=137)(image=image, bboxes=boxes, ids=labels)

    output = run(limits)
    assert list(output["ids"]) == ids
    kept = np.asarray(ids, dtype=int) - 1
    restored = output["bboxes"]
    # Compose restores coordinate precision in native byte order.
    assert restored.dtype == original.dtype.newbyteorder("=")
    assert restored.shape == (len(ids), 4)
    target = original if expected is None else expected
    np.testing.assert_allclose(restored, target[kept], rtol=0, atol=atol)
    if atol:
        np.testing.assert_array_equal(restored, run({})["bboxes"][kept])
    np.testing.assert_array_equal(boxes, original)
    assert labels == list(range(1, len(boxes) + 1))
    assert output["image"].shape == ((64, 64, 3) if crop else image.shape)
    assert not image.any() and not output["image"].any()


@pytest.mark.parametrize("mode", _MINIMUM_CASES)
def test_hbb_minimum_issue(mode: str) -> None:
    boxes = np.array(_MINIMUM_ROWS, dtype=np.float64)
    ids = [1, 2, 3, 4] if mode == "default" else [1, 2, 4]
    limits = _minima(mode)
    _assert_minimum_compose(boxes, ids, limits)
    _assert_minimum_compose(boxes.astype(np.float32), ids, limits, each=False)
    boxes[:, 2:] -= boxes[:, :2]
    _assert_minimum_compose(boxes, ids, limits, fmt="coco", atol=2**-14)


@pytest.mark.parametrize("mode", _MINIMUM_CASES[1:])
@pytest.mark.parametrize("start", [0, 384, pytest.param(_FRACTIONAL_START, id="fractional-origin")])
def test_hbb_minimum_neighbours(start: float, mode: str) -> None:
    rows = np.tile([start, start, start + 64, start + 64], (3, 1)).astype(float)
    rows[:, 3 if mode == "height" else 2] = start + np.array([63.999, 64, 64.001])
    if start == _FRACTIONAL_START:
        stored = convert_bboxes_to_albumentations(rows, "pascal_voc", (640, 640), bbox_type="hbb")
        np.testing.assert_array_equal(stored[1], np.repeat(_FRACTIONAL_EDGES, 2))
    _assert_minimum_compose(rows, [2, 3], _minima(mode), atol=2**-14)


@pytest.mark.parametrize("mode", _MINIMUM_CASES[1:])
@pytest.mark.parametrize("clip", [True, False])
def test_hbb_minimum_mask_selection(mode: str, clip: bool) -> None:
    limits = _minima(mode)
    rows = (np.array(_MINIMUM_ROWS) / 640).astype(np.float32)
    _assert_minimum_mask(rows, [1, 2, 4], limits, clip=clip)
    # Exercise the same boundaries in a larger, read-only, strided batch.
    _assert_minimum_mask(np.tile(rows, (3, 1)), [1, 2, 4, 5, 6, 8, 9, 10, 12], limits, clip=clip)
    _assert_minimum_mask(rows[:2], [1, 2], limits, clip=clip)
    _assert_minimum_mask(rows[:0], [], limits, clip=clip)
    _assert_minimum_mask(rows[2:3], [], limits, clip=clip)
    fractional = np.repeat(np.array([_FRACTIONAL_EDGES], dtype=np.float32), 2, axis=1)
    _assert_minimum_mask(fractional, [1], limits, clip=clip)
    _assert_minimum_mask(rows[1:2], [1], _minima(mode, 64, 32, 2048), (320, 640), clip=clip)
    _assert_minimum_mask(np.array([[0, 0, 63.99999, 63.99999]]) / 640, [], limits, clip=clip)


@pytest.mark.parametrize("mode", _MINIMUM_CASES[1:])
@pytest.mark.parametrize("clip", [True, False])
def test_hbb_minimum_predecessor(mode: str, clip: bool) -> None:
    predecessor = np.nextafter(np.float32(0.7), np.float32(0))
    smaller = np.array([[0.6, 0.6, predecessor, predecessor]], dtype=np.float32)
    _assert_minimum_mask(smaller, [], _minima(mode), clip=clip)


@pytest.mark.parametrize(("axis", "side"), [(0, "width"), (1, "height")])
@pytest.mark.parametrize("clip", [True, False])
def test_hbb_minimum_one_edge(axis: int, side: str, clip: bool) -> None:
    predecessor = np.nextafter(np.float32(0.7), np.float32(0))
    changed = np.array([[0.6, 0.6, 0.7, 0.7]], dtype=np.float32)
    changed[:, axis + 2] = predecessor
    _assert_minimum_mask(changed, [], _minima(side), clip=clip)
    boundary = np.array([[0.625, 0.625, 0.75, 0.75]] * 2, dtype=np.float32)
    boundary[0, axis + 2] = np.nextafter(np.float32(0.75), np.float32(0))
    for minimum in (64, 64 + 2**-15):
        _assert_minimum_mask(boundary, [2], _minima(side, minimum, minimum), (512, 512), clip=clip)


@pytest.mark.parametrize("clip", [True, False])
def test_hbb_minimum_common_area_path(clip: bool) -> None:
    start = 64 + 155 * 2**-22
    size = 64 + 2**-17
    normalized = (np.array([[start, start, start + size, start + size]]) / 640).astype(np.float32)
    _assert_minimum_mask(normalized, [1], _minima("width", size), clip=clip)

    mixed = normalized.copy()
    mixed[0, ::2] = _FRACTIONAL_EDGES
    _assert_minimum_mask(mixed, [], _minima("area", area=64 * size), clip=clip)
    _assert_minimum_mask(np.tile(mixed, (12, 1)), [], _minima("area", area=64 * size), clip=clip)
    # Transformed coordinates must use one common path for area in every format.
    for fmt in ("pascal_voc", "coco", "cxcywh", "yolo"):
        params = BboxParams(fmt, clip_after_transform=clip, **_minima("area", area=64 * size))
        _, keep = BboxProcessor(params).filter_with_keep_mask(mixed, (640, 640))
        np.testing.assert_array_equal(keep, [False])


@pytest.mark.parametrize("clip", [True, False])
def test_hbb_minimum_asymmetric_area(clip: bool) -> None:
    predecessor = np.nextafter(np.float32(0.7), np.float32(0))
    unit = 2**-17
    witness = np.array([[384 - 2 * unit, 384 - 2 * unit, 448 - 3 * unit, 448 + 2 * unit]])
    asymmetric = np.array([[0.6, 0.6, 0.7, 0.7]], dtype=np.float32)
    asymmetric[0, 2] = predecessor
    np.testing.assert_array_equal(
        convert_bboxes_to_albumentations(witness, "pascal_voc", (640, 640), "hbb"), asymmetric
    )
    for setting, ids in (("area", [1]), ("width-area", [])):
        _assert_minimum_mask(asymmetric, ids, _minima(setting), clip=clip)
        _assert_minimum_compose(witness, ids, _minima(setting), clip=clip, atol=2**-14)
    asymmetric[0, 2] = np.nextafter(predecessor, np.float32(0))
    _assert_minimum_mask(asymmetric, [], _minima("area"), clip=clip)


@pytest.mark.parametrize("each", [True, False])
def test_hbb_minimum_identical_corners(each: bool) -> None:
    # The two first boxes round to the same corners. Each second box is one pixel too narrow.
    yolo = np.array([[0.85, 0.5, 0.3, 0.1], [0.5, 0.5, 191 / 640, 0.1]])
    pascal = np.array([[448.000030517578125, 288, 640, 352], [224.5, 288, 415.5, 352]])
    shape = (640, 640)
    limits = _minima("width", 192)
    corners = convert_bboxes_to_albumentations(yolo, "yolo", shape, bbox_type="hbb")
    pixels = convert_bboxes_to_albumentations(pascal, "pascal_voc", shape, bbox_type="hbb")
    assert corners.dtype == pixels.dtype == np.float32
    np.testing.assert_array_equal(corners[0], pixels[0])
    for fmt, boxes, rows in (("yolo", yolo, corners), ("pascal_voc", pascal, pixels)):
        _assert_minimum_compose(boxes, [1], limits, fmt=fmt, each=each, atol=2**-14)
        _assert_minimum_mask(rows, [1], limits, fmt=fmt)
        processor = BboxProcessor(BboxParams(fmt, **limits))
        kept, mask = processor.filter_with_keep_mask(rows, (*shape, 3))
        np.testing.assert_array_equal(mask, [True, False])
        np.testing.assert_array_equal(kept, rows[:1])


@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize("guard", [{"min_visibility": 0.5}, {"max_accept_ratio": 2.0}], ids=["visibility", "ratio"])
def test_hbb_minimum_frame_limit(clip: bool, guard: dict[str, float]) -> None:
    # Both widths round to 64. Only clipping rules out a full span from a positive low edge.
    rows = np.array([[2**-26, 0, 1, 1], [-0.0, 0, 1, 1]], dtype=np.float32)
    limits = {**_minima("width"), **guard}
    _assert_minimum_mask(rows, [2] if clip else [1, 2], limits, (64, 64), clip=clip)


@pytest.mark.parametrize("clip", [True, False])
def test_hbb_minimum_preclip_visibility(clip: bool) -> None:
    rows = np.array([[-0.5, 0, 0.5, 1]], dtype=np.float32)
    limits = dict(_minima("default"), min_visibility=0.75)
    _assert_minimum_mask(rows, [] if clip else [1], limits, (64, 64), clip=clip)


@pytest.mark.parametrize("guard", [{"min_visibility": 0.5}, {"max_accept_ratio": 2.0}], ids=["visibility", "ratio"])
def test_hbb_minimum_nan_corner(guard: dict[str, float]) -> None:
    rows = np.array([[0, np.nan, 1, 1], [0, -0.0, 1, 1]], dtype=np.float32)
    _assert_minimum_mask(rows, [2], {**_minima("width"), **guard}, (64, 64), strided=False)


@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "read-only-strided"])
@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
@pytest.mark.parametrize(("count", "kept"), [(0, 0), (1, 0), (1, 1), (8, 0), (8, 4), (8, 8), (9, 0), (9, 5), (9, 9)])
def test_hbb_minimum_selection(count: int, kept: int, dtype: str, strided: bool) -> None:
    rows = np.empty((count, 4), dtype=dtype)
    rows[:] = [0, -0.0, 0.25, 1]
    rows[:kept, 2] = 0.75
    _assert_minimum_mask(rows, list(range(1, kept + 1)), _minima("width", 32), (64, 64), strided=strided)


@pytest.mark.parametrize("count", [1, 8, 9, 12])
@pytest.mark.parametrize("reflect", [False, True])
def test_hbb_minimum_shared_pixel_spacing(count: int, reflect: bool) -> None:
    # Near 2.25 the pixel step is 4u. Dividing by three maps successive
    # pixels to normalized offsets 0, 1, 3, 4, 5, 7, 8 in units of u.
    unit = 2**-24
    pixels = 2.25 + np.arange(7) * (4 * unit)
    expected = 0.75 + np.array([0, 1, 3, 4, 5, 7, 8]) * unit
    np.testing.assert_array_equal((pixels / 3).astype(np.float32), expected)
    # The lower midpoint belongs to the even first pixel. The odd
    # fourth pixel excludes its upper midpoint, so 16u is an open tie.
    source = np.array([[2.25 - 2 * unit, 0, 2.25 + 13.75 * unit, 1]])
    if reflect:
        source[:, [0, 2]] = -source[:, [2, 0]]
    rows = convert_bboxes_to_albumentations(source, "pascal_voc", (1, 3), "hbb")
    edges = [-expected[3], -expected[0]] if reflect else [expected[0], expected[3]]
    np.testing.assert_array_equal(rows[0, [0, 2]], edges)
    rows = np.repeat(rows, count, axis=0)
    for limit, ids in ((15.75 * unit, list(range(1, count + 1))), (16 * unit, [])):
        _assert_minimum_mask(rows, ids, _minima("width", limit), (1, 3), clip=not reflect)
    # Normalized offset six has no pixel preimage on either side of zero.
    rows[:, 0 if reflect else 2] = (-1 if reflect else 1) * (0.75 + 6 * unit)
    _assert_minimum_mask(rows, [], _minima("width", 21.5 * unit), (1, 3), clip=not reflect)


@pytest.mark.parametrize("count", [1, 9])
@pytest.mark.parametrize("reflect", [False, True])
def test_hbb_minimum_pixel_spacing_change(count: int, reflect: bool) -> None:
    # On opposite sides of 2 the pixel step doubles from 2u to 4u.
    # Each outer midpoint rounds to the even pixel, so their full span is attainable.
    unit = 2**-24
    source = np.array([[1.875 - 5 * unit, 0, 2.25 + 2 * unit, 1]])
    if reflect:
        source[:, [0, 2]] = -source[:, [2, 0]]
    rows = convert_bboxes_to_albumentations(source, "pascal_voc", (1, 3), "hbb")
    edges = [-0.75, -(0.625 - unit)] if reflect else [0.625 - unit, 0.75]
    np.testing.assert_array_equal(rows[0, [0, 2]], edges)
    rows = np.repeat(rows, count, axis=0)
    _assert_minimum_mask(rows, list(range(1, count + 1)), _minima("width", 0.375 + 7 * unit), (1, 3), clip=not reflect)

    # The adjacent high pixels normalize to offsets 1 and 3. Offset 2 has no pixel preimage.
    pixels = 2.25 + np.array([4, 8]) * unit
    np.testing.assert_array_equal((pixels / 3).astype(np.float32), 0.75 + np.array([1, 3]) * unit)
    rows[:, 0 if reflect else 2] = (-1 if reflect else 1) * (0.75 + 2 * unit)
    _assert_minimum_mask(rows, [], _minima("width", 0.375 + 13 * unit), (1, 3), clip=not reflect)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("count", [1, 9])
@pytest.mark.parametrize("dimension, high", [(2**26 + 3, 1 - 2**-24), (2**26 + 5, 1.0)])
def test_hbb_minimum_pixel_frame_intersection(count: int, transpose: bool, dimension: int, high: float) -> None:
    # The first pixel rounds down and normalizes to the predecessor of 1.
    # Its rounding cell reaches D + 1, but only D is visible after clipping.
    # The second dimension rounds up and normalizes to exactly 1.
    shape = (dimension, 1) if transpose else (1, dimension)
    for origin in (0, 1):
        pixels = np.tile([origin, 0, dimension, 1], (count, 1)).astype(float)
        if transpose:
            pixels = pixels[:, [1, 0, 3, 2]]
        rows = convert_bboxes_to_albumentations(pixels, "pascal_voc", shape, "hbb")
        assert rows[0, 3 if transpose else 2] == high
        ids = list(range(1, count + 1))
        for mode in ("height" if transpose else "width", "area"):
            span = dimension - origin
            _assert_minimum_mask(rows, ids, _minima(mode, span, span, span), shape)
            limit = span + 0.5
            limits = _minima(mode, limit, limit, limit)
            _assert_minimum_mask(rows, [], limits, shape)
            _assert_minimum_mask(rows, ids, limits, shape, clip=False)


@pytest.mark.parametrize("count", [1, 8, 9])
@pytest.mark.parametrize("transpose", [False, True])
def test_hbb_minimum_clipped_pixel_endpoint(count: int, transpose: bool) -> None:
    # The rounded frame normalizes below one. The overhanging
    # Pascal VOC corner reaches one through clipping.
    dimension = 2**26 + 3
    top, bottom = 528 - 2**-15, 536 + 2.5 * 2**-15
    shape = (dimension, 640) if transpose else (640, dimension)
    pixels = np.tile([0, top, 2**26 + 8, bottom], (count, 1))
    if transpose:
        pixels = pixels[:, [1, 0, 3, 2]]
    rows = convert_bboxes_to_albumentations(pixels, "pascal_voc", shape, "hbb")
    assert np.float32(float(np.float32(dimension)) / dimension) < 1
    assert rows[0, 3 if transpose else 2] > 1
    ids = list(range(1, count + 1))
    area = dimension * (bottom - top)
    limits = _minima("area", area=area)
    _assert_minimum_mask(rows, ids, limits, shape, fmt="pascal_voc")
    _assert_minimum_mask(rows, ids, limits, shape, clip=False)

    # Only the pixel path can attain this height. The next upper
    # midpoint is excluded because the rounded bottom pixel is odd.
    clipped = rows.clip(0, 1)
    _assert_minimum_mask(clipped, ids, limits, shape)
    open_area = dimension * (8 + 2**-13)
    _assert_minimum_mask(clipped, [], _minima("area", area=open_area), shape)

    # A nonzero low edge still reduces the visible span.
    clipped[:, int(transpose)] = 1 / dimension
    _assert_minimum_mask(clipped, ids, _minima("area", area=(dimension - 1) * (bottom - top)), shape)
    mode = "height-area" if transpose else "width-area"
    _assert_minimum_mask(clipped, [], _minima(mode, dimension, dimension, area), shape)


def test_hbb_minimum_clipped_pixel_low_tie() -> None:
    # At the frame midpoint the left corner rounds to an even pixel.
    # Just above it the pixel is odd and excludes that same midpoint.
    width = 2**24 + 1
    top, bottom = 3.5 + 3 * 2**-23, 4.5 + 2**-22
    boxes = np.array([[left, top, width + 3, bottom] for left in (width / 2, width / 2 + 0.125)])
    rows = convert_bboxes_to_albumentations(boxes, "pascal_voc", (5, width), "hbb")
    np.testing.assert_array_equal(rows[:, 0], [0.5 - 2**-25, 0.5])
    area = width / 2 * (bottom - top)
    _assert_minimum_mask(rows, [1, 2], _minima("area", area=np.nextafter(area, 0)), (5, width))
    _assert_minimum_mask(rows, [1], _minima("area", area=area), (5, width))


@pytest.mark.parametrize("each", [True, False])
def test_hbb_minimum_clipped_pixel_compose(each: bool) -> None:
    # The first inexact float32 frame. The three right edges normalize
    # below, at and above one, but all three visible areas are equal.
    width = 2**24 + 1
    # The other two edges are exact midpoints rounding to even pixels.
    # Their maximum separation is attained, so the frame must be closed.
    top, bottom = 3.5 + 3 * 2**-23, 4.5 + 2**-22
    boxes = np.array([[0, top, right, bottom] for right in (width, width + 1, width + 3, width - 128)])
    params = BboxParams(
        "pascal_voc",
        label_fields=["ids"],
        min_area=width * (bottom - top),
        clip_bboxes_on_input=True,
        check_each_transform=each,
    )
    transform = Compose([A.NoOp(p=1)], bbox_params=params, seed=137)
    result = transform(image=np.zeros((5, width, 1), dtype=np.uint8), bboxes=boxes, ids=[1, 2, 3, 4])
    assert list(result["ids"]) == [1, 2, 3]
    expected = np.tile([0, 3.5 + 2**-21, 2**24, 4.5], (3, 1))
    np.testing.assert_array_equal(result["bboxes"], expected)


@pytest.mark.parametrize("count", [1, 8, 9])
@pytest.mark.parametrize(
    "mode,clip",
    [("width", True), ("height", True), ("area", True), ("joint", True), ("width", False), ("height", False)],
)
def test_hbb_minimum_pixel_divisor_neighbour(count: int, mode: str, clip: bool) -> None:
    # The two dimensions share a binary64 divisor. The pixel after the
    # upper corner normalizes to 1, so it cannot enlarge the corner's cell.
    pixel, step = 2**55, 2**29
    divisor = pixel + 2 * step + 32
    high = 1 - 2**-24
    source = np.array([[pixel / 2 - 2 * step, 0, pixel - 4 * step, 1], [pixel / 2, 0, pixel, 1]], dtype=float)
    expected = np.array([[high / 2, 0, high, 1], [0.5, 0, 1, 1]])
    if not clip:
        source[:, [0, 2]] = -source[:, [2, 0]]
        expected[:, [0, 2]] = -expected[:, [2, 0]]
    transpose = mode == "height"
    if transpose:
        source = source[:, [1, 0, 3, 2]]
        expected = expected[:, [1, 0, 3, 2]]
    for dimension in (divisor, divisor + 3):
        shape = (dimension, 1) if transpose else (1, dimension)
        corners = convert_bboxes_to_albumentations(source, "pascal_voc", shape, "hbb")
        np.testing.assert_array_equal(corners, expected)
        rows = np.repeat(corners[:1], count, axis=0)
        for limit, ids in ((pixel / 2, list(range(1, count + 1))), (pixel / 2 + 4 * step, [])):
            width, height = (1, limit) if transpose else (limit, 1)
            limits = _minima(mode, width, height, limit)
            _assert_minimum_mask(rows, ids, limits, shape, clip=clip, fmt="pascal_voc")


@pytest.mark.parametrize("count", [1, 8, 9])
@pytest.mark.parametrize("mode", ["width", "height", "area", "joint"])
def test_hbb_minimum_pixel_divisor_equality(count: int, mode: str) -> None:
    # The low edge rounds to the even pixel 2**28. Its forward image
    # must retain that pixel even when the dimension rounds down by two.
    divisor = 2**54 + 2**29 + 16
    low = 2**28 - 8
    span = divisor - low
    transpose = mode == "height"
    box = [0, low, 1, divisor] if transpose else [low, 0, divisor, 1]
    expected = [0, 2**-26, 1, 1] if transpose else [2**-26, 0, 1, 1]
    for dimension in (divisor, divisor + 2):
        shape = (dimension, 1) if transpose else (1, dimension)
        rows = convert_bboxes_to_albumentations(np.tile(box, (count, 1)).astype(float), "pascal_voc", shape, "hbb")
        np.testing.assert_array_equal(rows, np.tile(expected, (count, 1)))
        for limit in (span - 8, span, span + 4):
            width, height = (1, limit) if transpose else (limit, 1)
            ids = list(range(1, count + 1)) if limit <= span else []
            _assert_minimum_mask(rows, ids, _minima(mode, width, height, limit), shape, fmt="pascal_voc")


@pytest.mark.parametrize("count", [1, 8, 9])
def test_hbb_minimum_pixel_divisor_rounds_up(count: int) -> None:
    pixel, step = 2**55, 2**29
    divisor = pixel + 6 * step + 288
    shape = (1, divisor - 3)
    # The high edge is the midpoint between pixel and its successor.
    low, high = pixel / 2 - 2 * step, pixel + 4 * step
    rows = convert_bboxes_to_albumentations(np.tile([low, 0, high, 1], (count, 1)), "pascal_voc", shape, "hbb")
    np.testing.assert_array_equal(rows, np.tile([0.5 - 2**-24, 0, 1 - 2**-23, 1], (count, 1)))
    _assert_minimum_mask(rows, list(range(1, count + 1)), _minima("width", high - low), shape, fmt="pascal_voc")
    # The physical frame is still three pixels shorter than the divisor.
    full = np.tile([0, 0, 1, 1], (count, 1)).astype(np.float32)
    _assert_minimum_mask(full, [], _minima("width", divisor), shape, fmt="pascal_voc")


@pytest.mark.parametrize("mode", ["width", "height", "area", "joint"])
@pytest.mark.parametrize("count", [1, 8, 9])
def test_hbb_minimum_clipped_center(count: int, mode: str) -> None:
    # True edges [base + 3.5, dimension] span 23.5 pixels. The rounded
    # pixel corners alone give an open bound at 23 after clipping.
    base = 2**26
    dimension = base + 27
    center = base + 15.25
    wide_x, wide_y = mode != "height", mode != "width"
    shape = (dimension if wide_y else 1, dimension if wide_x else 1)
    box = [center if wide_x else 0.5, center if wide_y else 0.5, 23.5 if wide_x else 1, 23.5 if wide_y else 1]
    rows = convert_bboxes_to_albumentations(np.tile(box, (count, 1)), "cxcywh", shape, "hbb")
    low, high = 1 - 5 * 2**-24, 1 - 2**-24
    expected = [low if wide_x else 0, low if wide_y else 0, high if wide_x else 1, high if wide_y else 1]
    np.testing.assert_array_equal(rows, np.tile(expected, (count, 1)))

    for limit in (22.5, 23, 23.5, 24):
        limits = _minima(mode, limit, limit, limit**2)
        keep = limit <= 23.5
        ids = list(range(1, count + 1)) if keep else []
        _assert_minimum_mask(rows, ids, limits, shape)
        # A processor configured for center coordinates must agree with the direct mask.
        processor = BboxProcessor(BboxParams("cxcywh", **limits))
        result, mask = processor.filter_with_keep_mask(rows, shape)
        np.testing.assert_array_equal(mask, np.full(count, keep))
        np.testing.assert_array_equal(result, rows if keep else rows[:0])


@pytest.mark.parametrize("count", [1, 9])
@pytest.mark.parametrize("mode", ["width", "area", "joint"])
@pytest.mark.parametrize("order", ["=", "S"], ids=["native", "swapped"])
@pytest.mark.parametrize(
    "dtype,size,corners,keep",
    [
        (np.float32, 640, [0.6, 0.6, 0.7, 0.7], True),
        (np.float64, 64, [2**-42, 0, 1, 1], False),
    ],
)
def test_hbb_minimum_byte_order(
    count: int, mode: str, order: str, dtype: type, size: int, corners: list[float], keep: bool
) -> None:
    limits = _minima(mode)
    ids = list(range(1, count + 1)) if keep else []
    shape = (size, size)
    rows = np.tile(corners, (count, 1)).astype(np.dtype(dtype).newbyteorder(order))
    _assert_minimum_mask(rows, ids, limits, shape)
    _assert_minimum_compose(rows, ids, limits, fmt="albumentations", shape=shape)
    if keep:
        _assert_minimum_mask(rows, ids, limits, shape, clip=False)


@pytest.mark.parametrize("mode", _MINIMUM_CASES[1:])
@pytest.mark.parametrize("count", [1, 8, 9])
@pytest.mark.parametrize("dtype,low", [(np.float32, 2**-26), (np.float64, 2**-60)])
@pytest.mark.parametrize("scalar", [float, np.float16, np.float32, np.float64, np.int64])
def test_hbb_minimum_scalar_precision(count: int, mode: str, dtype: type, low: float, scalar: type) -> None:
    # A positive low edge cannot span the clipped frame, even if subtraction
    # rounds to one in float32 or in float64. The full frame must still pass.
    rows = np.tile([0, 0, 1, 1], (count, 1)).astype(dtype)
    rows[0, int(mode == "height")] = low
    ids = list(range(2, count + 1))
    limits = {name: scalar(value) for name, value in _minima(mode).items()}
    _assert_minimum_mask(rows, ids, limits, (64, 64))
    if scalar is np.float32:
        _assert_minimum_compose(rows, ids, limits, fmt="albumentations", shape=(64, 64))


@pytest.mark.parametrize("count", [1, 8, 9])
@pytest.mark.parametrize("order", ["=", "S"], ids=["native", "swapped"])
@pytest.mark.parametrize("mode", ["width", "height", "area"])
@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize(
    "limit,keep",
    [
        pytest.param(np.float64(1), True, id="equality"),
        pytest.param(1 + 2**-14, True, id="python-float"),
        pytest.param(np.float64(1 + 2**-14), False, id="float64"),
        pytest.param(np.float32(1 + 2**-14), False, id="float32"),
    ],
)
def test_hbb_minimum_float16_storage(count: int, order: str, mode: str, clip: bool, limit: float, keep: bool) -> None:
    # The legacy float16 comparison promotes the array for NumPy scalar
    # thresholds. Converting them to Python floats would round the limit to 1.
    rows = np.tile([0, 0, 1, 1, 7], (count, 1)).astype(np.dtype(np.float16).newbyteorder(order))
    saved = rows.copy()
    rows.flags.writeable = False
    limits = _minima(mode, limit, limit, limit)
    result, mask = filter_bboxes_with_mask(rows, (1, 1), "hbb", clip_after_transform=clip, **limits)
    direct = filter_bboxes(rows, (1, 1), "hbb", clip_after_transform=clip, **limits)
    np.testing.assert_array_equal(mask, np.full(count, keep))
    for output in (result, direct):
        np.testing.assert_array_equal(output, saved if keep else saved[:0])
        assert output.dtype == (saved.dtype if keep else np.float32)
        assert not np.shares_memory(output, rows)
    np.testing.assert_array_equal(rows, saved)


@pytest.mark.parametrize("mode", ["width", "height", "area"])
@pytest.mark.parametrize("count", [2, 9])
def test_hbb_minimum_strict_underflow(count: int, mode: str) -> None:
    rows = np.tile([0, 0, 1, 1], (count, 1)).astype(float)
    rows[0, 3 if mode == "height" else 2] = 2.0**-1022 + 2.0**-1074
    ids = list(range(2, count + 1))
    limits = _minima(mode, 1, 1, 1)
    with np.errstate(under="raise"):
        for clip in (True, False):
            _assert_minimum_mask(rows, ids, limits, (64, 64), clip=clip)
        if mode == "area":
            # The exact area is 17/256. A surviving row can also have a tiny side.
            rows[0, 2:] = (17 / 16) * 2.0**-1022, 2.0**1018
            _assert_minimum_mask(rows, [1, *ids], _minima(mode, area=1 / 16), (1, 1), clip=False)
        assert np.geterr()["under"] == "raise"


@pytest.mark.parametrize("count", [1, 9])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("width", [1, 2], ids=["subtract", "scale"])
@pytest.mark.parametrize("min_area", [4, 5])
def test_hbb_minimum_overflowing_side(count: int, transpose: bool, width: int, min_area: int) -> None:
    # The first side reaches 2**1024 during subtraction or scaling, but the area is exactly 4.
    rows = np.tile([0.0, 0.0, 3.0, 2.0], (count, 1))
    rows[0] = [-(2.0**1023) if width == 1 else 0, 0, 2.0**1023, 2.0**-1022]
    shape = (1, width)
    if transpose:
        rows = rows[:, [1, 0, 3, 2]]
        shape = (width, 1)
    limits = dict(_minima("area", area=min_area), min_visibility=0.5)
    ids = list(range(1 if min_area == 4 else 2, count + 1))
    with np.errstate(over="ignore", invalid="raise"):
        _assert_minimum_mask(rows, ids, limits, shape, clip=False)


def test_hbb_minimum_batch_strict_underflow() -> None:
    # Width needs refinement on every row. Both the outward step of
    # the top edge and padding the unrelated area limit can underflow.
    top = np.finfo(np.float32).smallest_subnormal
    rows = np.tile(np.array([0.6, top, 0.7, 0.1], dtype=np.float32), (12, 1))
    limits = _minima("width-area", area=np.finfo(np.longdouble).smallest_subnormal)
    with np.errstate(under="raise"):
        _assert_minimum_mask(rows, list(range(1, 13)), limits)
        assert np.geterr()["under"] == "raise"


@pytest.mark.parametrize("count", [2, 9])
@pytest.mark.parametrize("order", ["=", "S"])
@pytest.mark.parametrize("mode", ["width", "height", "area"])
def test_hbb_minimum_visibility_invalid(count: int, order: str, mode: str) -> None:
    # The original area overflows, although both clipped sides are one.
    # Even a zero visibility threshold must still evaluate 0 * inf.
    rows = np.tile([0, 0, 1, 1], (count, 1)).astype(np.dtype(np.float32).newbyteorder(order))
    rows[0, 2:] = float(2**64)
    saved = rows.copy()
    rows.flags.writeable = False
    limits = _minima(mode, 1, 1, 1)
    settings = np.geterr()
    with np.errstate(over="ignore", invalid="raise"):
        for thresholds in (_minima("default"), limits):
            with pytest.raises(FloatingPointError, match="invalid value encountered in multiply"):
                filter_bboxes_with_mask(rows, (1, 1), "hbb", **thresholds)
        assert np.geterr()["invalid"] == "raise"
        _assert_minimum_mask(rows[1:], list(range(1, count)), limits, (1, 1))
    with np.errstate(over="ignore", invalid="ignore"):
        _assert_minimum_mask(rows, list(range(2, count + 1)), limits, (1, 1))
    assert np.geterr() == settings
    np.testing.assert_array_equal(rows, saved)


@pytest.mark.parametrize("count", [2, 8, 9])
def test_hbb_malformed_fast_path_shapes(count: int) -> None:
    # Unsupported ranks must follow the existing NumPy fallback, including
    # its error for too few columns and broadcasting on a trailing axis.
    rows = np.tile([0, 0, 1, 1], (count, 1)).astype(np.float32)
    with pytest.raises(IndexError):
        filter_bboxes_with_mask(rows[:, :3], (64, 64), "hbb", min_width=1)
    rows[:, :2] = 0.25
    check_bboxes(np.repeat(rows[:, :, None], 2, axis=2), (64, 64))
    cube = np.repeat(rows[:, :, None], 4, axis=2)
    result = convert_bboxes_from_albumentations(cube, "coco", (64, 64), "hbb")
    expected = np.broadcast_to(np.array([16, 16, 48, 48])[None, :, None], cube.shape)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shape", [(), (4,)])
def test_crop_bboxes_by_coords_invalid_rank(shape: tuple[int, ...]) -> None:
    with pytest.raises(IndexError):
        crop_bboxes_by_coords(np.ones(shape), (0, 1, 64, 65), (128, 64))


@pytest.mark.parametrize("transpose", [False, True])
def test_hbb_minimum_center_tie(transpose: bool) -> None:
    # YOLO with a non-dyadic pixel scale. Both half-step corner ties
    # round inwards. The last admissible size has an even significand,
    # so its upper midpoint is included, but the next float64 is not.
    unit = 2**-27
    stored = np.array([[0.625 + 32 * unit, 0, 0.875 + 32 * unit, 64]], dtype=np.float32) / 64
    limit = (0.25 + 10 * unit) * 80 / 64
    shape = (80, 1) if transpose else (1, 80)
    if transpose:
        stored = stored[:, [1, 0, 3, 2]]
    for mode in ("height" if transpose else "width", "area"):
        for threshold, ids in ((limit, [1]), (np.nextafter(limit, np.inf), [])):
            _assert_minimum_mask(stored, ids, _minima(mode, threshold, threshold, threshold), shape)


def test_hbb_minimum_subnormal_width() -> None:
    # At subnormal spacing u, a center of 32u and rounded half-width
    # of 32u give endpoints 0 and 64u. A size of 65u rounds down when
    # halved, but its upper midpoint 65.5u belongs to the next size.
    # A tall, unclipped second axis keeps the area above the existing floor.
    unit = 2**-149
    shape = (1, 50001)
    row = np.array([[0, 0, 64 * unit, 2.0**108]], dtype=np.float32)
    for width, ids in ((65.25, [1]), (65.5, [])):
        _assert_minimum_mask(row, ids, _minima("width", width * unit * shape[1]), shape, clip=False)


@pytest.mark.parametrize("size", [512, 640])
def test_hbb_minimum_positions(size: int) -> None:
    rows = np.array([[start, 40, start + 8, 80] for start in range(size - 7)], dtype=float)
    _assert_minimum_compose(rows, list(range(1, size - 6)), _minima("width", 8), shape=(size, size), atol=2**-14)


@pytest.mark.parametrize("count", [8, 9])
def test_hbb_minimum_aligned_batch(count: int) -> None:
    starts = 320.0 + np.arange(count)
    boxes = np.column_stack((starts, starts[::-1], starts + 8, starts[::-1] + 8))
    shape = (512, 512)
    limits = _minima("joint", 8.0, 8.0, 64.0)
    ids = list(range(1, count + 1))
    _assert_minimum_compose(boxes, ids, limits, shape=shape)
    _assert_minimum_mask((boxes / 512).astype(np.float32), ids, limits, shape)

    # A two-step shortfall, then two boxes with the right area but one short side.
    boxes[1, 2] -= 2**-14
    boxes[3, 2:] = boxes[3, :2] + [4, 16]
    boxes[5, 2:] = boxes[5, :2] + [16, 4]
    ids = [i for i in ids if i not in (2, 4, 6)]
    _assert_minimum_compose(boxes, ids, limits, shape=shape)
    _assert_minimum_mask((boxes / 512).astype(np.float32), ids, limits, shape)


@pytest.mark.parametrize("size", [512, 640])
def test_hbb_minimum_mixed_area_batch(size: int) -> None:
    # Dyadic and rounded normalization. Only the middle square in
    # each triple falls below the area limit, regardless of position.
    origin = 320 + np.arange(128)
    side = np.resize([8.0, 7.999, 8.001], len(origin))
    boxes = np.column_stack((origin, origin[::-1], origin + side, origin[::-1] + side))
    ids = [i + 1 for i in range(len(boxes)) if i % 3 != 1]
    limits = _minima("area", area=64)
    _assert_minimum_compose(boxes, ids, limits, shape=(size, size), atol=2**-14)
    _assert_minimum_mask(boxes.astype(np.float32) / size, ids, limits, (size, size))


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("order", ["=", "S"])
@pytest.mark.parametrize("low", [True, False])
def test_hbb_minimum_frame_extrema(dtype: str, order: str, low: bool) -> None:
    # A payload outside the frame must survive. After clipping, the
    # first row meets the area exactly and the second is too narrow.
    rows = np.tile([0, 0, 0.5, 0.5, 137], (12, 1)).astype(np.dtype(dtype).newbyteorder(order))
    rows[0, :4] = [-0.25, 0.5, 0.5, 1] if low else [0.5, 0.5, 1.25, 1]
    rows[1, :4] = [-0.5, 0, 0.25, 0.5] if low else [0.75, 0, 1.5, 0.5]
    rows.flags.writeable = False
    saved = rows.copy()
    out, mask = filter_bboxes_with_mask(rows, (16, 16), "hbb", **_minima("area", area=64))
    expected = saved.copy()
    expected[0, :4] = [0, 0.5, 0.5, 1] if low else [0.5, 0.5, 1, 1]
    np.testing.assert_array_equal(mask, np.arange(len(rows)) != 1)
    np.testing.assert_array_equal(out, expected[mask])
    np.testing.assert_array_equal(rows, saved)
    assert out.dtype == rows.dtype
    assert not np.shares_memory(out, rows)


@pytest.mark.parametrize("count", [11, 12, 13])
def test_hbb_minimum_open_midpoint_batch(count: int) -> None:
    # The low edge has odd significand, so the 18-step width at the
    # outer midpoints is unattainable. Scaling by 64 preserves the tie.
    unit = 2**-24
    rows = np.tile(np.array([0.5 + unit, 0, 0.5 + 18 * unit, 1], dtype=np.float32), (count, 1))
    for mode, limit in (("width", 18 * unit * 64), ("area", 18 * unit * 64**2)):
        for value, ids in ((limit, []), (np.nextafter(limit, 0), list(range(1, count + 1)))):
            _assert_minimum_mask(rows, ids, _minima(mode, width=value, area=value), (64, 64))


@pytest.mark.parametrize("count", [11, 12, 13])
@pytest.mark.parametrize("mode", ["area", "joint"])
def test_hbb_minimum_translated_batch(count: int, mode: str) -> None:
    # Translating by five pixels preserves the rounding pattern on the 640 grid.
    # Every stored area falls just short, but only row two is actually too small.
    starts = 384.0 + 5 * np.arange(count)
    boxes = np.column_stack((starts, starts + 0.375, starts + 64, starts + 64.375))
    boxes[1] = [384, 384, 448 - 2**-15, 448 - 2**-15]
    ids = [1, *range(3, count + 1)]
    limits = _minima(mode)
    _assert_minimum_compose(boxes, ids, limits, atol=2**-14)
    _assert_minimum_mask((boxes / 640).astype(np.float32), ids, limits)


@pytest.mark.parametrize("mode", ["width", "area"])
def test_hbb_minimum_clipped_visibility(mode: str) -> None:
    rows = np.array([[-32, 384, 64, 448], [-32, 384, 63, 448]], dtype=np.float32) / 640
    limits = _minima(mode)
    _assert_minimum_mask(rows, [1], limits)
    _assert_minimum_mask(rows, [1, 2], limits, clip=False)
    _assert_minimum_mask(rows, [], dict(limits, min_visibility=0.75))


def test_hbb_minimum_ratio_and_area_floor() -> None:
    limits = _minima("width")
    _assert_minimum_mask(np.array([[0.6, 0.6, 0.7, 0.65]], dtype=np.float32), [], dict(limits, max_accept_ratio=1.5))
    _assert_minimum_mask(np.array([[-1, 0, 0, 1], [0, 0, 1e-9, 1e-9]]), [], _minima("default"))


@pytest.mark.parametrize("name", ["min_width", "min_height", "min_area"])
def test_hbb_minimum_negative_limit(name: str) -> None:
    with pytest.raises(ValueError):
        BboxParams("pascal_voc", **{name: -1})


def test_hbb_minimum_conjunction() -> None:
    sizes = [(63, 67), (67, 63), (64, 64), (64, 65), (65, 65)]
    boxes = np.array([[384, 384, 384 + w, 384 + h] for w, h in sizes], dtype=float)
    _assert_minimum_compose(boxes, [4, 5], _minima("joint", area=4160))
    _assert_minimum_mask((boxes / 640).astype(np.float32), [4, 5], _minima("joint", area=4160))


def test_hbb_minimum_replay() -> None:
    def inputs() -> dict:
        return {
            "image": np.zeros((640, 640, 3), dtype=np.uint8),
            "bboxes": np.array(_MINIMUM_ROWS, dtype=float),
            "ids": [1, 2, 3, 4],
        }

    params = BboxParams("pascal_voc", label_fields=["ids"], **_minima("joint"))
    original = ReplayCompose([A.NoOp(p=1)], bbox_params=params)(**inputs())
    replayed = ReplayCompose.replay(original["replay"], **inputs())
    for result in (original, replayed):
        assert list(result["ids"]) == [1, 2, 4]
        np.testing.assert_array_equal(result["bboxes"], np.array(_MINIMUM_ROWS)[[0, 1, 3]])


@pytest.mark.parametrize("mode", _MINIMUM_CASES)
@pytest.mark.parametrize("native", [True, False])
def test_hbb_minimum_rounded_pass(mode: str, native: bool) -> None:
    delta = 2**-36 if native else 2**-20
    rows = np.array([[delta, 0, 64, 64], [0, delta, 64, 64], [0, 0, 64, 64]])
    coords = (rows / 64).astype(np.float64 if native else np.float32)
    ids = {"default": [1, 2, 3], "width": [2, 3], "height": [1, 3]}.get(mode, [3])
    fmt = "albumentations" if native else "pascal_voc"
    limits = _minima(mode)
    _assert_minimum_compose(coords if native else rows, ids, limits, fmt=fmt, shape=(64, 64))
    _assert_minimum_mask(coords, ids, limits, (64, 64))

    equal = np.array([[0.6, 0.6, 0.7, 0.7]] if native else [[2, 2, 66, 66]], dtype=float)
    _assert_minimum_compose(equal, [1], limits, fmt=fmt)
    _assert_minimum_mask(equal if native else (equal / 640).astype(np.float32), [1], limits)
    if not native:
        pair = rows[[0, 0]]
        pair[1, 2] += delta
        _assert_minimum_compose(pair, [1, 2], limits, shape=(64, 64), clip=False, expected=rows[[0, 0]])
        _assert_minimum_mask(coords[[0, 0]], [1, 2], limits, (64, 64), clip=False)


@pytest.mark.parametrize("mode", _MINIMUM_CASES)
@pytest.mark.parametrize("transpose", [False, True])
def test_hbb_minimum_unclipped(mode: str, transpose: bool) -> None:
    rows = np.array([[-32, 384, 32, 448], [-32, 384, 31, 448], [-32, 384, 32, 447], [-32, 384, 33, 449]], dtype=float)
    limits = _minima(mode)
    if transpose:
        rows = rows[:, [1, 0, 3, 2]]
        limits["min_width"], limits["min_height"] = limits["min_height"], limits["min_width"]
    with pytest.raises(ValueError, match="Expected"):
        _assert_minimum_compose(rows, [], limits)
    for clip in (False, True):
        expected = np.clip(rows, 0, 640) if clip else rows
        ids = {"default": [1, 2, 3, 4], "height": [1, 2, 4], "width": [] if clip else [1, 3, 4]}.get(
            mode,
            [] if clip else [1, 4],
        )
        _assert_minimum_compose(rows, ids, limits, clip=clip, clip_input=clip, expected=expected)
        _assert_minimum_mask((rows / 640).astype(np.float32), ids, limits, clip=clip)

    start = _FRACTIONAL_START
    near_edge = 448 - 2**-15
    outside = np.array(
        [[-start - 64, -start - 64, -start, -start], [768, 768, 832, 832], [-near_edge, -near_edge, -384, -384]]
    )
    coords = (outside.astype(np.float32).astype(float) / 640).astype(np.float32)
    ids = [1, 2, 3] if mode == "default" else [1, 2]
    _assert_minimum_compose(outside, ids, limits, clip=False, atol=2**-14)
    _assert_minimum_mask(coords, ids, limits, clip=False)
    _assert_minimum_mask(coords, [], limits)


@pytest.mark.parametrize("mode", _MINIMUM_CASES)
@pytest.mark.parametrize("fmt", ["coco", "cxcywh", "yolo"])
def test_hbb_minimum_size_fields(mode: str, fmt: str) -> None:
    unit = 2**-27
    shape = (64, 80 if fmt == "yolo" else 64)
    if fmt == "coco":
        width, height, small = 1 + 6 * unit, 1 - 5 * unit, 1 - 2**-12
        boxes = np.array(
            [[0, 0, width, height], [4 * unit, 2 * unit, width, height], [4 * unit, 2 * unit, small, small]]
        )
        corners = [[0, 0, 1, 1 - 8 * unit], [4 * unit, 2 * unit, 1, 1 - 8 * unit], [4 * unit, 2 * unit, small, small]]
        limits = _minima(mode, width, height, 1)
    else:
        side_limit, small = 0.25 + 9 * unit, 0.25 - 2**-12
        offset = 32 * unit if fmt == "yolo" else 0
        boxes = np.array([[0.75 + offset, 0.75, side, side] for side in (side_limit, small)])
        if fmt == "yolo":
            boxes /= 64
        lo, hi = 0.75 - small / 2, 0.75 + small / 2
        corners = [[0.625 + offset, 0.625, 0.875 + offset, 0.875], [lo + offset, lo, hi + offset, hi]]
        limits = _minima(mode, side_limit * shape[1] / 64, side_limit, side_limit * side_limit * shape[1] / 64)
    coords = np.array(corners, dtype=np.float32) / 64
    ids = list(range(1, len(boxes) + int(mode == "default")))
    np.testing.assert_array_equal(convert_bboxes_to_albumentations(boxes, fmt, shape, "hbb"), coords)
    _assert_minimum_compose(boxes, ids, limits, fmt=fmt, shape=shape, atol=2**-28 if fmt == "yolo" else 2**-22)
    _assert_minimum_mask(coords, ids, limits, shape)
    if fmt == "coco" and mode in ("width", "height"):
        # The rounded width has an even significand, the height an odd one.
        tie = _minima(mode, 1 + 8 * unit, 1 - 4 * unit)
        _assert_minimum_mask(coords[1:2], [1] if mode == "width" else [], tie, shape)


def _coco_corners(corners: np.ndarray) -> np.ndarray:
    result = corners.copy()
    result[:, 2:] -= result[:, :2]
    return result


@pytest.mark.parametrize("mode", _MINIMUM_CASES)
@pytest.mark.parametrize("clip", [True, False])
def test_hbb_minimum_clipped_size_fields(mode: str, clip: bool) -> None:
    unit, base = 2**-29, 0.25
    side_limit, small = base + 11 * unit, base - 2**-12
    shape = (64, 64)
    boxes = np.array([[-12 * unit, -12 * unit, side, side] for side in (base + 23 * unit, small + 12 * unit)])
    raw = np.array([[-12 * unit, -12 * unit, side, side] for side in (base, small)], dtype=np.float32) / 64
    coords = raw.clip(0, 1)
    np.testing.assert_array_equal(convert_bboxes_to_albumentations(boxes, "coco", shape, "hbb"), raw)
    params = BboxParams("coco", clip_bboxes_on_input=True, clip_after_transform=clip)
    np.testing.assert_array_equal(BboxProcessor(params).check_and_convert(boxes.copy(), shape), coords)
    ids = [1, 2] if mode == "default" else [1]
    limits = _minima(mode, side_limit, side_limit, side_limit * side_limit)
    _assert_minimum_compose(
        boxes,
        ids,
        limits,
        fmt="coco",
        shape=shape,
        clip=clip,
        clip_input=True,
        expected=_coco_corners(coords * 64),
    )
    if clip:
        _assert_minimum_mask(raw, ids, limits, shape)
    elif mode == "default":
        _assert_minimum_compose(
            boxes, ids, limits, fmt="coco", shape=shape, clip=False, expected=_coco_corners(raw * 64)
        )
    _assert_minimum_mask(coords, ids, limits, shape, clip=clip)
    kept = filter_bboxes(coords, shape, "hbb", clip_after_transform=clip, **limits)
    _assert_minimum_mask(kept, ids, limits, shape, clip=clip)
    if mode != "default":
        stricter = base + 32 * unit
        _assert_minimum_mask(coords, [], _minima(mode, stricter, stricter, stricter**2), shape, clip=clip)
        _assert_minimum_mask(coords.astype(float), [], limits, shape, clip=clip)

    if mode == "area" and clip:
        # The original areas straddle 4096. The large height rounds to 32832,
        # leaving the exact same stored geometry after clipping the low edge.
        lost = np.array([[0, 0, 63.999, 64], [0, -32768, 63.999, 32832.0015]])
        visible = np.tile(lost[0], (2, 1))
        same = (visible.astype(np.float32).astype(float) / 640).astype(np.float32)
        np.testing.assert_array_equal(BboxProcessor(params).check_and_convert(lost.copy(), (640, 640)), same)
        for setting, survivors in (("default", [1, 2]), ("area", [])):
            _assert_minimum_compose(
                lost,
                survivors,
                _minima(setting),
                fmt="coco",
                clip_input=True,
                expected=visible,
                atol=2**-14,
            )
            _assert_minimum_mask(same, survivors, _minima(setting))


@pytest.mark.parametrize("mode", (*_MINIMUM_CASES, "width-area"))
@pytest.mark.parametrize("transpose, clip", [(False, False), (True, False), (False, True)])
def test_hbb_minimum_clipped_axis_crop(mode: str, transpose: bool, clip: bool) -> None:
    unit, base = 2**-29, 0.25
    visible_width, small = base + 15 * unit, base - 2**-12
    # Rows one, two and four share a clipped width. The last height is one
    # normalized 2**-24 step too short even with the full width uncertainty.
    boxes = np.array(
        [
            [-8 * unit, 0.25, base + 23 * unit, 1.5],
            [-8 * unit, 2.25, base + 23 * unit, 1.5],
            [-8 * unit, 0.25, small + 8 * unit, 1.5],
            [-8 * unit, 6.25, base + 23 * unit, 1.5 - 2**-18],
        ]
    )
    corners = np.array(
        [[0, -0.75, base, 0.75], [0, 1.25, base, 2.75], [0, -0.75, small, 0.75], [0, 5.25, base, 6.75 - 2**-18]],
        dtype=np.float32,
    )
    limits = _minima(mode, visible_width, 1.5, visible_width * 1.5)
    ids = [1, 2, 3] if mode in ("default", "height") else [1, 2]
    if mode in ("default", "width"):
        ids.append(4)
    if clip and mode in ("height", "area", "joint", "width-area"):
        ids = [2]
    if transpose:
        boxes = boxes[:, [1, 0, 3, 2]]
        corners = corners[:, [1, 0, 3, 2]]
        limits["min_width"], limits["min_height"] = limits["min_height"], limits["min_width"]
    _assert_minimum_compose(
        boxes,
        ids,
        limits,
        fmt="coco",
        shape=(64, 128) if transpose else (128, 64),
        clip=clip,
        clip_input=True,
        expected=_coco_corners(corners.clip(0, 64) if clip else corners),
        crop=(1, 0, 65, 64) if transpose else (0, 1, 64, 65),
    )
    _assert_minimum_mask(corners / 64, ids, limits, (64, 64), clip=clip)
    if mode == "area" and not clip and not transpose:
        # A stored height of 1.5 alone no longer suffices. Slightly greater
        # COCO heights round to the same corners and still meet the area.
        stricter = _minima("area", area=(base + 17 * unit) * 1.5)
        _assert_minimum_mask(corners / 64, [1, 2], stricter, (64, 64), clip=False)
    if mode == "width" and not clip and not transpose:
        crop_unit = 2**-17
        limits = _minima(mode, 96 + 15 * crop_unit / 16)
        _assert_minimum_compose(
            np.array([[-crop_unit / 2, 0.25, 96 + 23 * crop_unit / 16, 1.5]]),
            [1],
            limits,
            fmt="coco",
            shape=(64, 128),
            clip=False,
            clip_input=True,
            expected=np.array([[0, 0.25, 96, 1.5]]),
            crop=(0, 0, 64, 64),
        )
        _assert_minimum_mask(np.array([[0, 0.25, 96, 1.75]], dtype=np.float32) / 64, [1], limits, (64, 64), clip=False)


@pytest.mark.parametrize("border_mode", [cv2.BORDER_WRAP, cv2.BORDER_REFLECT_101, cv2.BORDER_REFLECT])
@pytest.mark.parametrize(
    ("transform_class", "kwargs"),
    [
        (A.Affine, {"scale": (0.5, 0.5)}),
        (A.Rotate, {"angle_range": (45, 45)}),
        (A.Pad, {"padding": 200}),
        (A.CenterCrop, {"height": 500, "width": 500, "pad_if_needed": True}),
    ],
)
def test_border_modes_label_rotated_obb_copies(transform_class, kwargs, border_mode):
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.fillPoly(
        image, obb_to_polygons(np.array([[10, 20, 70, 40, 30]], np.float32)).round().astype(np.int32), (255,) * 3
    )
    transform = transform_class(**kwargs, border_mode=border_mode, p=1.0)
    pipeline = A.Compose(
        [transform],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb", label_fields=["labels"]),
    )
    result = pipeline(image=image, bboxes=np.array([[10, 20, 70, 40, 30]], dtype=np.float32), labels=np.array(["a"]))

    boxes = result["bboxes"]
    covered = np.zeros(result["image"].shape[:2], dtype=np.uint8)
    cv2.fillPoly(covered, obb_to_polygons(boxes).round().astype(np.int32), 1)
    covered = cv2.dilate(covered, np.ones((5, 5), np.uint8))
    assert list(result["labels"]) == ["a"] * len(boxes)
    assert not np.any((result["image"][..., 0] > 127) & (covered == 0))


@pytest.mark.parametrize(
    ("image_shape", "bbox"),
    [
        ((100, 400), [40, 30, 60, 90, 45]),
        ((400, 100), [30, 40, 90, 60, 45]),
    ],
)
def test_noop_keeps_obb_inside_non_square_image(image_shape: tuple[int, int], bbox: list[int]) -> None:
    transform = A.Compose([A.NoOp(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"))

    result = transform(image=np.zeros((*image_shape, 3), np.uint8), bboxes=np.array([bbox], np.float32))

    np.testing.assert_allclose(result["bboxes"], [bbox], rtol=1e-6)


@pytest.mark.parametrize("image_shape", [(100, 100), (100, 400)])
@pytest.mark.parametrize("bbox", [[1, 44, 11, 56, 90], [2.330127, 44, 12.330127, 56, 30]])
def test_noop_keeps_obb_touching_image_edge(image_shape: tuple[int, int], bbox: list[float]) -> None:
    transform = A.Compose([A.NoOp(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"))

    result = transform(image=np.zeros((*image_shape, 3), np.uint8), bboxes=np.array([bbox], np.float32))

    np.testing.assert_allclose(result["bboxes"], [bbox], rtol=1e-6)


@pytest.mark.parametrize(
    ("image_shape", "bbox", "expected"),
    [
        ((100, 400), [100, 30, 300, 70, 30], [103.397, 0, 296.603, 100, 0]),
        ((400, 100), [30, 100, 70, 300, 30], [0, 103.397, 100, 296.603, 0]),
    ],
)
def test_noop_clips_obb_corners_in_pixels_on_non_square_image(
    image_shape: tuple[int, int],
    bbox: list[int],
    expected: list[float],
) -> None:
    transform = A.Compose(
        [A.NoOp(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"),
    )

    result = transform(image=np.zeros((*image_shape, 3), np.uint8), bboxes=np.array([bbox], np.float32))

    np.testing.assert_allclose(result["bboxes"], [expected], atol=1e-3)


@pytest.mark.parametrize(
    ("coord_format", "image_shape", "bbox"),
    [
        ("cxcywh", (100, 100), [25, 50, 60, 3, 45]),
        ("pascal_voc", (100, 100), [-5, 48.5, 55, 51.5, 45]),
        ("pascal_voc", (100, 200), [145, 48.5, 205, 51.5, 60]),
        ("yolo", (100, 200), [0.125, 0.5, 0.3, 0.03, 45]),
        ("albumentations", (200, 100), [-0.05, 0.4925, 0.55, 0.5075, 60]),
    ],
)
def test_obb_inside_image_passes_when_unrotated_rectangle_does_not(
    coord_format: str,
    image_shape: tuple[int, int],
    bbox: list[float],
) -> None:
    transform = A.Compose([A.NoOp(p=1)], bbox_params=A.BboxParams(coord_format=coord_format, bbox_type="obb"))
    bboxes = np.array([bbox], np.float32)

    result = transform(image=np.zeros((*image_shape, 3), np.uint8), bboxes=bboxes)

    np.testing.assert_allclose(result["bboxes"], bboxes, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bbox", [[-30, 48.5, 30, 51.5, 10], [10, 10, 30, 130, 0]])
def test_obb_with_corners_and_rectangle_outside_image_is_rejected(bbox: list[float]) -> None:
    transform = A.Compose([A.NoOp(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"))

    with pytest.raises(ValueError, match="to be in the range"):
        transform(image=np.zeros((100, 100, 3), np.uint8), bboxes=np.array([bbox], np.float32))


def test_mosaic_cells_treat_obbs_as_rotated_boxes() -> None:
    image = np.zeros((100, 100, 3), np.uint8)
    bboxes = np.array([[-5, 48.5, 55, 51.5, 45]], np.float32)
    transform = A.Compose(
        [A.Mosaic(grid_yx=(1, 1), target_size=(100, 100), cell_shape=(100, 100), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"),
    )

    result = transform(image=image, bboxes=bboxes, mosaic_metadata=[])

    np.testing.assert_allclose(result["bboxes"], bboxes, rtol=1e-5)


def test_convert_bboxes_accepts_yolo_obb_wider_than_the_image():
    bboxes = np.array([[0.5, 0.5, 3.0, 0.05, 90.0]], dtype=np.float32)

    result = convert_bboxes_to_albumentations(bboxes, "yolo", (400, 100), "obb", check_validity=True)

    np.testing.assert_allclose(result, [[-1.0, 0.475, 2.0, 0.525, 90.0]], rtol=0, atol=1e-6)


def test_mosaic_clips_rotated_corners_at_cell_edge():
    transform = A.Compose(
        [A.Mosaic(grid_yx=(1, 2), cell_shape=(100, 100), target_size=(100, 200), center_range=(0.5, 0.5), p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"),
        seed=0,
    )
    wide = np.zeros((100, 300, 3), np.uint8)
    # The center crop keeps source columns 100-200, so this box crosses the right edge of the cell.
    crossing = np.array([[190.0, 45.0, 210.0, 55.0, 45.0]], np.float32)

    result = transform(image=wide, bboxes=crossing, mosaic_metadata=[{"image": wide, "bboxes": crossing}])

    half_extent = 15 / np.sqrt(2)
    clipped = [100 - half_extent, 50 - half_extent, 100, 50 + half_extent, 0.0]
    shifted = np.add(clipped, [100, 0, 100, 0, 0])
    np.testing.assert_allclose(result["bboxes"], [clipped, shifted], atol=1e-3)


@pytest.mark.parametrize(
    ("transform", "keeps_all"),
    [
        (A.BBoxSafeRandomCrop(p=1), True),
        (A.RandomSizedBBoxSafeCrop(height=100, width=100, p=1), True),
        (A.BBoxSubsetSafeRandomCrop(subset_fraction_range=(1, 1), p=1), True),
        (A.AtLeastOneBBoxRandomCrop(height=120, width=120, p=1), False),
    ],
)
@pytest.mark.parametrize("bbox_type", ["hbb", "obb"])
def test_bbox_safe_crops_do_not_cut_boxes(transform, keeps_all: bool, bbox_type: str) -> None:
    image = np.zeros((200, 300, 3), np.uint8)
    boxes = np.array([[60, 95, 140, 105, 45], [170.5, 60.3, 240.2, 90.7, 20]], np.float32)
    if bbox_type == "hbb":
        boxes = boxes[:, :4]
    if bbox_type == "obb":
        corners = np.stack([cv2.boxPoints(((x, y), (w, h), angle)) for x, y, w, h, angle in _center_size_angle(boxes)])
        low, high = corners.min(axis=1), corners.max(axis=1)
    else:
        low, high = boxes[:, :2], boxes[:, 2:]
    pipeline = A.ReplayCompose(
        [transform],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type=bbox_type),
        seed=0,
    )

    crops = set()
    for _ in range(300):
        replay = pipeline(image=image, bboxes=boxes)["replay"]
        crop = replay["transforms"][0]["params"]["params"]["crop_coords"]
        crops.add(crop)
        x_min, y_min, x_max, y_max = crop
        contained = np.all((low >= (x_min - 1e-3, y_min - 1e-3)) & (high <= (x_max + 1e-3, y_max + 1e-3)), axis=1)
        assert contained.all() if keeps_all else contained.any()
    # A transform that always returned the full image would pass the checks above.
    assert len(crops) > 1


def test_safe_crop_keeps_the_angle_of_an_obb_ending_just_above_a_pixel() -> None:
    image = np.zeros((20, 20, 3), np.uint8)
    box = np.array([[5, 7.92886148, 15, 12.07113852, 45]], np.float32)
    pipeline = A.Compose(
        [A.BBoxSafeRandomCrop(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"), seed=0
    )

    angles = [pipeline(image=image, bboxes=box)["bboxes"][0][4] for _ in range(300)]

    assert all(angle == pytest.approx(45) for angle in angles)


def test_at_least_one_crop_keeps_sampling_when_the_box_is_larger_than_the_crop() -> None:
    image = np.zeros((200, 200, 3), np.uint8)
    box = np.array([[40, 95, 160, 105, -45]], np.float32)
    pipeline = A.ReplayCompose(
        [A.AtLeastOneBBoxRandomCrop(height=20, width=20, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"),
        seed=0,
    )

    crops = {
        pipeline(image=image, bboxes=box)["replay"]["transforms"][0]["params"]["params"]["crop_coords"]
        for _ in range(50)
    }

    assert len(crops) > 1


def _center_size_angle(boxes: np.ndarray) -> np.ndarray:
    return np.column_stack(((boxes[:, :2] + boxes[:, 2:4]) / 2, boxes[:, 2:4] - boxes[:, :2], boxes[:, 4]))


def _obb_pipeline_with_clip_on_input() -> A.Compose:
    return A.Compose(
        [A.NoOp()],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb", clip_bboxes_on_input=True),
    )


def test_clip_bboxes_on_input_keeps_an_obb_whose_corners_are_inside() -> None:
    # The stored x_min is -5, but the rotated corners span x 2.7..47.3.
    box = np.array([[-5, 48.5, 55, 51.5, 45]], np.float32)

    result = _obb_pipeline_with_clip_on_input()(image=np.zeros((100, 100, 3), np.uint8), bboxes=box)["bboxes"]

    np.testing.assert_allclose(result, box, atol=1e-4)


def test_clip_bboxes_on_input_wraps_the_clipped_corners_of_an_obb_crossing_the_edge() -> None:
    box = np.array([[-30, 48.5, 80, 51.5, 45]], np.float32)
    original = box.copy()
    reach = np.sqrt(0.5) * (55 + 1.5)  # half extent of the rotated corners around the center (25, 50)

    result = _obb_pipeline_with_clip_on_input()(image=np.zeros((100, 100, 3), np.uint8), bboxes=box)["bboxes"]

    np.testing.assert_allclose(result, [[0, 50 - reach, 25 + reach, 50 + reach, 0]], atol=1e-3)
    np.testing.assert_array_equal(box, original)


@pytest.mark.parametrize("filter_invalid_bboxes", [False, True])
@pytest.mark.parametrize("box", [[90, 10, 10, 90, 45], [40, 40, 40, 60, 30], [40, 40, 60, 40, 30]])
def test_clip_bboxes_on_input_does_not_turn_an_empty_or_reversed_obb_into_a_valid_box(
    box: list[float],
    filter_invalid_bboxes: bool,
) -> None:
    image = np.zeros((100, 100, 3), np.uint8)
    boxes = np.array([box], np.float32)

    def run(clip_bboxes_on_input: bool) -> np.ndarray | str:
        pipeline = A.Compose(
            [A.NoOp()],
            bbox_params=A.BboxParams(
                coord_format="pascal_voc",
                bbox_type="obb",
                clip_bboxes_on_input=clip_bboxes_on_input,
                filter_invalid_bboxes=filter_invalid_bboxes,
            ),
        )
        try:
            return pipeline(image=image, bboxes=boxes)["bboxes"]
        except ValueError as error:
            return str(error).split(" for bbox")[0]

    assert str(run(clip_bboxes_on_input=True)) == str(run(clip_bboxes_on_input=False))


def test_clip_bboxes_on_input_leaves_the_callers_albumentations_array_unchanged() -> None:
    boxes = np.array([[-0.3, 0.485, 0.8, 0.515, 45], [0.2, 0.2, 0.4, 0.4, 10]], np.float32)
    original = boxes.copy()
    pipeline = A.Compose(
        [A.NoOp()],
        bbox_params=A.BboxParams(coord_format="albumentations", bbox_type="obb", clip_bboxes_on_input=True),
    )

    result = pipeline(image=np.zeros((100, 100, 3), np.uint8), bboxes=boxes)["bboxes"]

    np.testing.assert_array_equal(boxes, original)
    assert result[0, 4] == 0


def test_min_visibility_is_evaluated_per_step_for_chained_crops() -> None:
    """min_visibility compares each step with the box entering it, so chained crops multiply (issue #736)."""
    image = np.zeros((480, 640, 3), np.uint8)
    boxes = np.array([[0, 0, 100, 100]], np.float32)
    chain = [A.Crop(40, 0, 640, 480, p=1), A.Crop(20, 0, 600, 480, p=1)]

    def run(transforms: list, **kwargs: bool) -> list:
        params = A.BboxParams(coord_format="pascal_voc", min_visibility=0.5, **kwargs)
        return A.Compose(transforms, bbox_params=params)(image=image, bboxes=boxes)["bboxes"].tolist()

    assert run(chain) == [[0.0, 0.0, 40.0, 100.0]]
    assert run(chain, check_each_transform=False) == []
    assert run([A.Crop(60, 0, 620, 480, p=1)]) == []


def test_clip_bboxes_geometry_collapses_an_oriented_box_whose_polygon_misses_the_image() -> None:
    # The corner extents of this box overlap the top-left corner, but the rotated polygon lies outside the image.
    bboxes = np.array([[-0.08, -0.025, 0.04, -0.015, -45.0], [0.2, 0.2, 0.4, 0.3, 0.0]])
    clipped = clip_bboxes_geometry(bboxes, (100, 100), "obb")

    assert clipped[0, 2] == clipped[0, 0]
    assert clipped[0, 3] == clipped[0, 1]
    np.testing.assert_array_equal(clipped[1], bboxes[1])


def test_oriented_box_that_misses_the_image_after_a_crop_is_removed() -> None:
    result = A.Compose(
        [A.CropAndPad(px=(-50, 0, 0, -50), border_mode=cv2.BORDER_CONSTANT, keep_size=False, p=1.0)],
        bbox_params=A.BboxParams(coord_format="albumentations", bbox_type="obb", label_fields=["labels"]),
        seed=0,
    )(image=np.zeros((100, 100, 3), np.uint8), bboxes=np.array([[0.42, 0.475, 0.54, 0.485, -45.0]]), labels=[0])

    assert len(result["bboxes"]) == 0
