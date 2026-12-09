from unittest.mock import patch

import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations.core.analytics.settings import settings
from albumentations.core.bbox_utils import (
    _filter_hbb_with_mask,
    convert_bboxes_from_albumentations,
    convert_bboxes_to_albumentations,
    masks_from_bboxes,
    normalize_bboxes,
    polygons_to_obb,
)
from albumentations.core.keypoints_utils import (
    convert_keypoints_from_albumentations,
    convert_keypoints_to_albumentations,
    filter_keypoints,
)
from albumentations.core.label_manager import LabelManager

FORMATS = ["coco", "pascal_voc", "yolo", "cxcywh"]


def assert_same(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.flags["C_CONTIGUOUS"] == expected.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(actual, expected)


def reference_to_albumentations(bboxes, source_format, shape):
    source = bboxes.copy().astype(np.float32)
    result = source.copy()
    if source_format == "coco":
        result[:, 2:4] = source[:, :2] + source[:, 2:4]
    elif source_format in {"yolo", "cxcywh"}:
        half = source[:, 2:4] / 2
        result[:, :2] = source[:, :2] - half
        result[:, 2:4] = source[:, :2] + half
    if source_format != "yolo":
        height, width = shape
        result[:, :4] = result[:, :4].astype(float) / np.array([width, height, width, height], dtype=float)
    return result


def reference_from_albumentations(bboxes, target_format, shape):
    height, width = shape
    corners = bboxes[:, :4]
    if target_format != "yolo":
        corners = corners * np.array([width, height, width, height], dtype=float)
    result = np.zeros_like(bboxes)
    result[:, 4:] = bboxes[:, 4:]
    if target_format == "pascal_voc":
        result[:, :4] = corners
        return result
    result[:, :2] = corners[:, :2] if target_format == "coco" else (corners[:, :2] + corners[:, 2:4]) / 2
    result[:, 2:4] = corners[:, 2:4] - corners[:, :2]
    return result


@pytest.mark.parametrize("box_format", FORMATS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.uint16])
@pytest.mark.parametrize("order", ["C", "F"])
def test_bbox_conversions_match_reference(box_format, dtype, order):
    rng = np.random.default_rng(137)
    bboxes = np.asarray(rng.uniform(1, 300, (50, 6)).astype(dtype), order=order)
    original = bboxes.copy()

    internal = convert_bboxes_to_albumentations(bboxes, box_format, (333, 517), "hbb")

    assert_same(internal, reference_to_albumentations(bboxes, box_format, (333, 517)))
    np.testing.assert_array_equal(bboxes, original)
    for source in (internal, np.asarray(internal, dtype=np.float64, order=order)):
        assert_same(
            convert_bboxes_from_albumentations(source, box_format, (333, 517), "hbb"),
            reference_from_albumentations(source, box_format, (333, 517)),
        )


def test_cxcywh_obb_conversion_matches_box_points():
    rng = np.random.default_rng(137)
    bboxes = rng.uniform(20, 200, (30, 6)).astype(np.float32)
    corners = np.array([cv2.boxPoints(((x, y), (w, h), a)) for x, y, w, h, a in bboxes[:, :5].tolist()])
    expected = bboxes.copy()
    obb = polygons_to_obb(corners)
    expected[:, :4] = obb[:, :4].astype(float) / np.array([300, 200, 300, 200], dtype=float)
    expected[:, 4] = obb[:, 4]

    assert_same(convert_bboxes_to_albumentations(bboxes, "cxcywh", (200, 300), "obb"), expected)


@pytest.mark.parametrize("order", ["C", "F"])
def test_normalize_bboxes_returns_an_owned_c_contiguous_array(order):
    bboxes = np.asarray(np.arange(36, dtype=np.float32).reshape(6, 6), order=order)

    result = normalize_bboxes(bboxes, (10, 20))

    assert_same(result, np.ascontiguousarray(bboxes / np.array([20.0, 10.0, 20.0, 10.0, 1.0, 1.0])))
    assert not np.shares_memory(result, bboxes)


def test_masks_from_bboxes_matches_pixel_comparison():
    rng = np.random.default_rng(137)
    bboxes = np.concatenate(
        [rng.uniform(-30, 40, (300, 4)), [[-5, -5, -1, -1], [0, 0, 100, 100], [8, 2, 3, 9], [20, 20, 30, 30]]],
    ).astype(np.float32)
    y, x = np.ogrid[:12, :15]
    expected = np.array(
        [(x0 <= x) & (x < x1) & (y0 <= y) & (y < y1) for x0, y0, x1, y1 in bboxes.astype(int)],
        dtype=np.uint8,
    )

    assert_same(masks_from_bboxes(bboxes, (12, 15)), expected)
    assert masks_from_bboxes(np.empty((0, 4)), (12, 15)).shape == (0, 12, 15)


@pytest.mark.parametrize("clip_after_transform", [True, False])
@pytest.mark.parametrize("min_visibility", [0.0, 0.4])
def test_hbb_filter_matches_reference(clip_after_transform, min_visibility):
    rng = np.random.default_rng(137)
    height, width = 70, 90
    for index in range(300):
        bboxes = rng.uniform(-0.5, 1.5, (int(rng.integers(1, 20)), 5)).astype(np.float32)
        if index % 2:
            bboxes[:, :4] = np.sort(rng.uniform(0, 1, (len(bboxes), 2, 2)), axis=1).reshape(len(bboxes), 4)
        if index % 7 == 0:
            bboxes[0, index % 4] = [np.inf, -np.inf][index % 2]
        clipped = np.concatenate([bboxes[:, :4].clip(0, 1), bboxes[:, 4:]], axis=1) if clip_after_transform else bboxes
        sides = (clipped[:, 2:4] - clipped[:, :2]) * np.array([width, height], dtype=np.float32)
        with np.errstate(invalid="ignore"):
            original = (bboxes[:, 2:4] - bboxes[:, :2]) * np.array([width, height], dtype=np.float32)
            original_area = original[:, 0] * original[:, 1]
            area = sides[:, 0] * sides[:, 1]
            keep = (
                (original_area >= 1e-7)
                & (area >= 1e-7)
                & (area >= min_visibility * original_area)
                & (sides >= -1e-7).all(axis=1)
            )

            result, keep_mask = _filter_hbb_with_mask(
                bboxes,
                (height, width),
                min_area=0,
                min_visibility=min_visibility,
                min_width=0,
                min_height=0,
                max_accept_ratio=None,
                clip_after_transform=clip_after_transform,
            )

        np.testing.assert_array_equal(keep_mask, keep)
        np.testing.assert_array_equal(result, clipped[keep] if keep.any() else np.empty((0, 5)))
        assert not np.shares_memory(result, bboxes)


@pytest.mark.parametrize("coord_format", ["xy", "yx", "xya", "xys", "xyas", "xysa", "xyz"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("angle_in_degrees", [True, False])
def test_keypoint_conversions_match_reference(coord_format, dtype, angle_in_degrees):
    rng = np.random.default_rng(137)
    keypoints = rng.uniform(0, 90, (40, len(coord_format) + 1)).astype(dtype)
    columns = {"x": 0, "y": 1, "z": 2, "a": 3, "s": 4}
    expected = np.zeros((40, 6), dtype=np.result_type(np.float32, dtype))
    for source, name in enumerate(coord_format):
        expected[:, columns[name]] = keypoints[:, source]
    if "a" in coord_format:
        angles = np.radians(expected[:, 3]) if angle_in_degrees else expected[:, 3]
        expected[:, 3] = np.mod(angles, 2 * np.pi)
    expected[:, 5] = keypoints[:, -1]

    internal = convert_keypoints_to_albumentations(keypoints, coord_format, (100, 100), True, angle_in_degrees)

    assert_same(internal, expected)
    restored = convert_keypoints_from_albumentations(
        internal,
        coord_format,
        (100, 100, 100) if coord_format == "xyz" else (100, 100),
        True,
        angle_in_degrees,
    )
    angle = np.mod(internal[:, 3], 2 * np.pi)
    if angle_in_degrees:
        angle = np.degrees(angle)
    expected_restored = np.stack(
        [angle if name == "a" else internal[:, columns[name]] for name in coord_format] + [internal[:, 5]],
        axis=1,
    )
    assert_same(restored, expected_restored)


@pytest.mark.parametrize("rows", [0, 1, 20])
def test_filter_keypoints_returns_a_detached_array_when_all_visible(rows):
    keypoints = np.ones((rows, 5), dtype=np.float32)

    result = filter_keypoints(keypoints, (10, 10), remove_invisible=True)

    np.testing.assert_array_equal(result, keypoints)
    assert result.shape == keypoints.shape
    assert rows == 0 or not np.shares_memory(result, keypoints)


def reference_label_swap(keypoints, column, mapping, owner_column):
    if owner_column is not None:
        for owner in np.unique(keypoints[:, owner_column]):
            rows = np.where(keypoints[:, owner_column] == owner)[0]
            keypoints[rows] = reference_label_swap(keypoints[rows].copy(), column, mapping, None)
        return keypoints
    labels = keypoints[:, column].astype(int)
    processed = set()
    for source, target in mapping.items():
        if source in processed or target in processed:
            continue
        source_rows = np.where(labels == source)[0]
        target_rows = np.where(labels == target)[0]
        if len(source_rows) and len(target_rows):
            saved = keypoints[source_rows].copy()
            keypoints[source_rows] = keypoints[target_rows]
            keypoints[target_rows] = saved
            processed.update((source, target))
        elif len(source_rows):
            keypoints[source_rows, column] = target
            processed.add(source)
    return keypoints


@pytest.mark.parametrize("owner_column", [None, 6])
def test_keypoint_label_swap_matches_reference(owner_column):
    transform = A.HorizontalFlip()
    rng = np.random.default_rng(137)
    for _ in range(600):
        keypoints = rng.uniform(0, 60, (int(rng.integers(1, 20)), 7)).astype(np.float32)
        keypoints[:, 5] = rng.integers(0, 6, len(keypoints))
        keypoints[:, 6] = rng.integers(0, 4, len(keypoints))
        mapping = dict(zip(rng.permutation(6)[:4].tolist(), rng.integers(0, 6, 4).tolist(), strict=True))
        try:
            expected = reference_label_swap(keypoints.copy(), 5, mapping, owner_column)
        except ValueError:
            with pytest.raises(ValueError, match="zip"):
                transform._apply_single_field_mapping(keypoints.copy(), 5, mapping, owner_column)
            continue

        assert_same(transform._apply_single_field_mapping(keypoints, 5, mapping, owner_column), expected)


def make_instances(count, mask_dtype=np.uint8):
    rng = np.random.default_rng(137)
    instances = []
    for index in range(count):
        mask = np.zeros((32, 48), dtype=mask_dtype)
        # Every third instance has an empty mask and must be dropped.
        if index % 3 != 2:
            mask[index % 30, index % 46] = 1
        keypoint_count = index % 4
        instances.append(
            {
                "mask": mask,
                "bbox": np.array([1, 1, 20, 20], dtype=np.float32),
                "keypoints": rng.uniform(2, 20, (keypoint_count, 2)).astype(np.float32),
                "bbox_labels": {"name": f"box{index}"},
                "keypoint_labels": {"joint": [f"{index}-{joint}" for joint in range(keypoint_count)]},
            },
        )
    return instances


@pytest.mark.parametrize("mask_target", ["masks", "mask"])
@pytest.mark.parametrize("mask_dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("count", [0, 1, 2, 16, 17, 140])
@pytest.mark.parametrize("flip", [A.HorizontalFlip, A.VerticalFlip])
def test_instance_binding_groups_rows_per_instance(mask_target, mask_dtype, count, flip):
    transform = A.Compose(
        [flip(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["name"]),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["joint"]),
        instance_binding=[mask_target, "bboxes", "keypoints"],
    )
    instances = make_instances(count, mask_dtype)
    image = np.zeros((32, 48, 3), dtype=np.uint8)

    result = transform(image=image, instances=instances)["instances"]

    kept = [instance for index, instance in enumerate(instances) if index % 3 != 2]
    assert [instance["bbox_labels"]["name"] for instance in result] == [i["bbox_labels"]["name"] for i in kept]
    for actual, source in zip(result, kept, strict=True):
        expected = source["keypoints"].copy()
        if flip is A.HorizontalFlip:
            expected[:, 0] = 47 - expected[:, 0]
        else:
            expected[:, 1] = 31 - expected[:, 1]
        np.testing.assert_allclose(actual["keypoints"], expected, rtol=0, atol=1e-5)
        assert actual["mask"].dtype == mask_dtype
        np.testing.assert_array_equal(actual["mask"], np.flip(source["mask"], axis=int(flip is A.HorizontalFlip)))
        assert actual["keypoint_labels"]["joint"] == source["keypoint_labels"]["joint"]


@pytest.mark.parametrize(
    "labels",
    [[1], [1.5, True], [np.float64(1)], [np.float32(1)], [np.int64(1)], ["a", 1], [1, "a"], (1, 2), range(3)],
)
def test_label_numeric_detection_matches_per_item_check(labels):
    metadata = LabelManager()._analyze_input(labels)

    assert metadata.is_numerical == all(isinstance(label, (int, float)) for label in labels)


def test_opted_out_compose_collects_no_telemetry_data():
    with (
        patch.dict(settings._settings, {"telemetry": True}),
        patch("albumentations.core.composition.get_telemetry_client"),
        patch("albumentations.core.composition.get_environment_info") as environment,
        patch("albumentations.core.composition.collect_pipeline_info") as pipeline,
    ):
        A.Compose([A.NoOp()], telemetry=False)

    environment.assert_not_called()
    pipeline.assert_not_called()


@pytest.mark.parametrize("coord_format", ["xy", "xya"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tiny_negative_angle_wraps_to_zero(coord_format, dtype):
    keypoints = np.array([[1, 2, 0, -np.finfo(dtype).tiny, 0]], dtype=dtype)

    result = convert_keypoints_from_albumentations(keypoints, coord_format, (10, 10), check_validity=True)

    np.testing.assert_array_equal(result, np.array([[1, 2, 0]], dtype=dtype)[:, : len(coord_format)])


def test_scale_is_not_range_checked_as_an_angle_for_volumes():
    keypoints = np.array([[1, 2, 3, 0, 7]], dtype=np.float32)

    result = convert_keypoints_from_albumentations(keypoints, "xyz", (10, 10, 10), check_validity=True)

    np.testing.assert_array_equal(result, np.array([[1, 2, 3]], dtype=np.float32))


@pytest.mark.parametrize("keypoint", [[20, 2, 3, 0, 7], [1, 2, 20, 0, 7]])
def test_volume_keypoints_out_of_bounds_are_still_rejected(keypoint):
    keypoints = np.array([keypoint], dtype=np.float32)

    with pytest.raises(ValueError, match="to be in range"):
        convert_keypoints_from_albumentations(keypoints, "xyz", (10, 10, 10), check_validity=True)
