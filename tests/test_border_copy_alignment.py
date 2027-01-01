"""Boxes and keypoints of border copies must land on the pixels that the border mode copies."""

import contextlib
import gc
import inspect
import json
import pickle
import random
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier
from typing import Any

import cv2
import numpy as np
import pytest
import torch

import albumentations as A
from albumentations.augmentations.crops import functional as fcrops
from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.augmentations.geometric._border_copies import bbox_copy_id_stride, keypoint_copy_id_stride
from albumentations.core import transforms_interface
from albumentations.core.keypoints_utils import convert_keypoints_to_albumentations
from albumentations.core.transform_params import SampledParamsError, required_parameter_names

_MODES = [cv2.BORDER_REFLECT_101, cv2.BORDER_REFLECT, cv2.BORDER_WRAP]
# Every case maps pixels onto pixels, so labels and pixels can be compared exactly. Pads and shifts span several tiles.
_CASES = [
    ((17, 23), A.Pad, {"padding": (70, 55)}),
    ((17, 23), A.PadIfNeeded, {"min_height": 120, "min_width": 150}),
    ((17, 23), A.RandomCrop, {"height": 110, "width": 140, "pad_if_needed": True}),
    ((17, 23), A.CropAndPad, {"px": 55, "keep_size": False}),
    # Crops the left columns before padding, so the copies follow the cropped image.
    ((17, 23), A.CropAndPad, {"px": (40, 30, 33, -3), "keep_size": False}),
    ((17, 23), A.Affine, {"translate_px": {"x": (61, 61), "y": (-47, -47)}, "interpolation": cv2.INTER_NEAREST}),
    ((16, 80), A.Affine, {"rotate": (90, 90), "interpolation": cv2.INTER_NEAREST}),
    ((16, 80), A.Rotate, {"angle_range": (90, 90), "interpolation": cv2.INTER_NEAREST}),
]


@pytest.mark.parametrize("border_mode", _MODES)
@pytest.mark.parametrize(("shape", "transform_class", "kwargs"), _CASES)
def test_border_copies_follow_the_pixels(
    shape: tuple[int, int],
    transform_class: type[A.DualTransform],
    kwargs: dict[str, Any],
    border_mode: int,
) -> None:
    image = np.zeros((*shape, 1), dtype=np.uint8)
    # Quarter turns of a wide image sample only its middle columns, so the marked block sits there.
    x = shape[1] // 2 - 3
    image[3:8, x : x + 6] = 100
    image[4, x + 1] = 255
    pipeline = A.Compose(
        [transform_class(**kwargs, border_mode=border_mode, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        seed=137,
    )
    result = pipeline(
        image=image,
        bboxes=np.array([[x, 3, x + 6, 8]], dtype=np.float32),
        keypoints=np.array([[x + 1, 4]], dtype=np.float32),
    )

    output = result["image"][..., 0]
    height, width = output.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats((output > 0).astype(np.uint8))
    blobs = sorted([x, y, x + w, y + h] for x, y, w, h, _ in stats[1:].tolist())
    boxes = np.clip(result["bboxes"], 0, [width, height, width, height])
    assert blobs
    np.testing.assert_allclose(sorted(boxes.tolist()), blobs, atol=1e-3)

    markers = sorted(np.argwhere(output == 255)[:, ::-1].tolist())
    np.testing.assert_allclose(sorted(result["keypoints"].tolist()), markers, atol=1e-3)


@pytest.mark.parametrize("border_mode", [cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, *_MODES])
def test_safe_rotate_zero_preserves_corner_labels_without_border_copies(border_mode: int) -> None:
    corners = np.array([[0, 0], [31, 0], [31, 31], [0, 31]], dtype=np.float32)
    transform = A.Compose(
        [A.SafeRotate(angle_range=(0, 0), border_mode=border_mode, p=1)],
        keypoint_params=A.KeypointParams("xy", label_fields=["ids"]),
    )

    result = transform(image=np.zeros((32, 32, 3), dtype=np.uint8), keypoints=corners.copy(), ids=[0, 1, 2, 3])

    np.testing.assert_array_equal(result["ids"], [0, 1, 2, 3])
    np.testing.assert_array_equal(result["keypoints"], corners)


@pytest.mark.parametrize("remove_invisible", [True, False])
@pytest.mark.parametrize("y", [6.9, 7.0])
def test_safe_rotate_keeps_visible_keypoints_from_second_reflection(y: float, remove_invisible: bool) -> None:
    transform = A.Compose(
        [A.SafeRotate(angle_range=(30.5, 30.5), border_mode=cv2.BORDER_REFLECT_101, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=remove_invisible, label_fields=["tags"]),
    )
    result = transform(
        image=np.zeros((8, 16, 3), np.uint8),
        keypoints=np.array([[4, y]], np.float32),
        tags=["tip"],
    )

    # REFLECT_101 shares rows 0 and 7. Both copies at each shared edge count, even when they coincide.
    source_y = np.array([y - 14, -y, y, 14 - y])
    angle = np.deg2rad(30.5)
    cosine, sine = np.cos(angle), np.sin(angle)
    dx, dy = 4 - 7.5, source_y - 3.5
    expected_x = 7.5 + (16 / 17) * (cosine * dx + sine * dy)
    expected_y = 3.5 + (8 / 15) * (-sine * dx + cosine * dy)
    np.testing.assert_allclose(result["keypoints"], np.column_stack((expected_x, expected_y)), rtol=0, atol=1e-5)
    assert list(result["tags"]) == ["tip"] * 4


@pytest.mark.parametrize("border_mode", [cv2.BORDER_WRAP, cv2.BORDER_REFLECT])
@pytest.mark.parametrize(("remove_invisible", "check_each_transform"), [(True, False), (False, True), (True, True)])
def test_safe_rotate_copies_keypoints_outside_a_previous_crop(
    border_mode: int, remove_invisible: bool, check_each_transform: bool
) -> None:
    transform = A.Compose(
        [
            A.Crop(x_min=0, y_min=1, x_max=64, y_max=17, p=1),
            A.SafeRotate(angle_range=(15, 15), border_mode=border_mode, p=1),
        ],
        keypoint_params=A.KeypointParams(
            "xy", remove_invisible=remove_invisible, check_each_transform=check_each_transform, label_fields=["tags"]
        ),
    )
    result = transform(image=np.zeros((17, 64, 3), np.uint8), keypoints=np.array([[58.5, 0]], np.float32), tags=["tip"])

    if remove_invisible and check_each_transform:
        assert result["keypoints"].shape == (0, 2)
        assert len(result["tags"]) == 0
        return

    # Crop leaves y = -1. Two tiles below, y = 31 rotates back into view in both modes.
    source_y = [-1, 15, 31] if border_mode == cv2.BORDER_WRAP else [0, -1, 31]
    dx, dy = 58.5 - 31.5, np.array(source_y) - 7.5
    cosine, sine = np.cos(np.deg2rad(15)), np.sin(np.deg2rad(15))
    expected_x = 31.5 + (64 / 65) * (cosine * dx + sine * dy)
    expected_y = 7.5 + (16 / 32) * (-sine * dx + cosine * dy)
    np.testing.assert_allclose(result["keypoints"], np.column_stack((expected_x, expected_y)), rtol=0, atol=1e-5)
    assert list(result["tags"]) == ["tip"] * 3


@pytest.mark.parametrize("remove_invisible", [True, False])
def test_safe_rotate_rounds_reflections_only_after_projection(remove_invisible: bool) -> None:
    angle = np.rad2deg(np.arctan2(3, 4))
    transform = A.Compose(
        [A.SafeRotate(angle_range=(angle, angle), border_mode=cv2.BORDER_REFLECT_101, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=remove_invisible, label_fields=["tags"]),
    )
    # The upper reflection maps to Y = 4 + (9/16) * (-0.6 * (x - 7) + 0.8 * (-y - 4)).
    # The first two land exactly on -0.5. The third is just outside, even at float32 precision.
    delta = 2**-20
    points = np.array([[7, 6], [7 + 12 * delta, 6 - 9 * delta], [7 + 10 * delta, 6 - 7 * delta]], np.float32)
    tags = ["control", "edge", "outside"]
    result = transform(image=np.zeros((9, 15, 3), np.uint8), keypoints=points, tags=tags)

    assert list(result["tags"]) == ["control", "edge", *tags, *tags]
    np.testing.assert_array_equal(result["keypoints"][:2, 1], [-0.5, -0.5])
    np.testing.assert_allclose(result["keypoints"][:2, 0], [1.7058824, 1.705895], rtol=0, atol=1e-6)


@pytest.mark.parametrize("border_mode", _MODES)
def test_safe_rotate_orders_distant_border_copies_and_originals(border_mode: int) -> None:
    transform = A.Compose(
        [A.SafeRotate(angle_range=(180, 180), border_mode=border_mode, p=1)],
        keypoint_params=A.KeypointParams("xyas", remove_invisible=False, label_fields=["tags"]),
    )
    period_x, period_y = (10, 6) if border_mode == cv2.BORDER_REFLECT_101 else (11, 7)
    dx, dy = 10001 * period_x, 10001 * period_y
    points = np.array([[3 + dx, 1 + dy, 30, 2], [5, 3, 60, 1]], np.float32)
    result = transform(image=np.zeros((7, 11, 3), np.uint8), keypoints=points, tags=["far", "center"])

    # The distant copy comes from a negative tile for wrap and a positive odd tile for reflection.
    originals = [[7 - dx, 5 - dy, 210, 2], [5, 3, 240, 1]]
    if border_mode == cv2.BORDER_WRAP:
        expected = [[7, 5, 210, 2], *originals]
        tags = ["far", "far", "center"]
    else:
        # Mirroring both axes cancels the half turn.
        expected = [*originals, [3, 1, 30, 2]]
        tags = ["far", "center", "far"]
    np.testing.assert_allclose(result["keypoints"], expected, rtol=0, atol=3e-5)
    assert list(result["tags"]) == tags


@pytest.mark.parametrize(
    ("border_mode", "count"), [(cv2.BORDER_WRAP, 3), (cv2.BORDER_REFLECT, 4), (cv2.BORDER_REFLECT_101, 6)]
)
def test_safe_rotate_corner_copy_is_independent_of_other_keypoints(border_mode: int, count: int) -> None:
    transform = A.Compose(
        [
            A.Crop(x_min=0, y_min=1, x_max=5, y_max=3, p=1),
            A.SafeRotate(angle_range=(30.900868, 30.900868), border_mode=border_mode, p=1),
        ],
        keypoint_params=A.KeypointParams("xy", check_each_transform=False, label_fields=["tags"]),
    )
    image = np.zeros((3, 5, 3), np.uint8)
    points = np.array([[3.1180344, 0.5], [1, 0]], np.float32)
    alone = transform(image=image, keypoints=points[:1], tags=["edge"])
    together = transform(image=image, keypoints=points, tags=["edge", "outside"])

    # After cropping, y = -0.5. The outer tile projects just above (4.5, 1.5) and rounds onto that corner.
    assert list(alone["tags"]) == ["edge"] * count
    np.testing.assert_array_equal(alone["keypoints"], together["keypoints"][np.equal(together["tags"], "edge")])
    corners = 2 if border_mode == cv2.BORDER_REFLECT else 1
    np.testing.assert_array_equal(alone["keypoints"][-corners:], [[4.5, 1.5]] * corners)


def test_safe_rotate_distant_original_does_not_replace_the_last_corner_copy() -> None:
    angle = np.rad2deg(np.arctan2(3, 4) - 2.14e-7)
    transform = A.Compose(
        [A.SafeRotate(angle_range=(angle, angle), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False),
    )
    points = np.array([[25 + 3 * 2**-19, -0.5 - 3 * 19]], np.float32)
    result = transform(image=np.zeros((19, 40, 3), np.uint8), keypoints=points)["keypoints"]

    assert result.shape == (4, 2)
    assert result[0, 1] < -0.5
    np.testing.assert_array_equal(result[-1], [39.5, 18.5])


@pytest.mark.parametrize("x", [2**62 - 2**38, 2**62, 2**62 + 2**39, -(2**62), 2**79])
def test_safe_rotate_reflection_at_large_tile_indices(x: int) -> None:
    # The first three inputs are adjacent float32 values at the switch from int64 to Python integers.
    transform = A.Compose(
        [A.SafeRotate(angle_range=(180, 180), border_mode=cv2.BORDER_REFLECT, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False, label_fields=["tags"]),
    )
    points = np.array([[x, 1], [5, 3]], np.float32)
    result = transform(image=np.zeros((7, 11, 3), np.uint8), keypoints=points, tags=["far", "center"])

    quotient, remainder = divmod(x, 11)
    # A mirror reverses x before the half turn and lies at +quotient instead of -quotient.
    mirrored = quotient % 2 != 0
    copy_first = (quotient if mirrored else -quotient) < 0
    assert list(result["tags"]) == (["far", "far", "center"] if copy_first else ["far", "center", "far"])
    out = result["keypoints"]
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[0 if copy_first else -1], [remainder if mirrored else 10 - remainder, 5])
    np.testing.assert_array_equal(out[2 if copy_first else 1], [5, 3])
    assert out[1 if copy_first else 0, 0] == -x


@pytest.mark.parametrize("border_mode", _MODES)
def test_safe_rotate_overflow_keeps_visible_copies_and_other_points_on_replay(border_mode: int) -> None:
    transform = A.ReplayCompose(
        [A.SafeRotate(angle_range=(a, a), border_mode=border_mode, p=1) for a in (90, 180)],
        keypoint_params=A.KeypointParams("xy", label_fields=["tags"], remove_invisible=False),
    )
    image = np.zeros((8, 64, 3), np.uint8)
    points = np.array([[0, 1e38], [1, 1]], np.float32)
    tags = ["far", "keep"]
    # The quarter turn scales y by 8 into x. Only the distant original exceeds float32.
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        result = transform(image=image, keypoints=points, tags=tags)
    record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"]), allow_nan=False))
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        replay = A.ReplayCompose.replay(record, image=image.copy(), keypoints=points.copy(), tags=list(tags))

    expected = [[59.5, -0.4375], [51.5, -0.3125]]
    if border_mode == cv2.BORDER_REFLECT_101:
        # Two coincident copies at x = 0, followed by a reflection across the last row.
        expected = [[43.5, -0.4375]] * 2 + [[51.5, -0.3125]] + [[43.5, 0.4375]] * 2 + [[51.5, 0.3125]]
        tags = ["far", "far", "keep"] * 2
    for output in (result, replay):
        assert output["keypoints"].dtype == np.float32
        np.testing.assert_array_equal(output["keypoints"], expected)
        assert list(output["tags"]) == tags


@pytest.mark.parametrize("angle", [0, 1e-10, 180])
@pytest.mark.parametrize("count", [1, 2])
def test_safe_rotate_skips_nonfinite_intermediate_coordinates_before_tiling(angle: float, count: int) -> None:
    # A preceding transform can produce an infinite pixel position after Compose validated the inputs.
    points = np.array([[np.inf, 1, 0, 0, 1, 7], [5, 3, 0, 0, 1, 8]], np.float32)[:count]
    transform = A.SafeRotate(angle_range=(angle, angle), border_mode=cv2.BORDER_WRAP, p=1)
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        out = transform(image=np.zeros((7, 11, 3), np.uint8), keypoints=points)["keypoints"]

    assert out.shape == (count - 1, 6)
    np.testing.assert_array_equal(out[:, [0, 1, 5]], points[1:, [0, 1, 5]])


@pytest.mark.parametrize("angle", [0, 1e-10])
def test_safe_rotate_identity_drops_overflowed_previous_step_with_warning(angle: float) -> None:
    pipeline = A.Compose(
        [
            A.SafeRotate(angle_range=(90, 90), border_mode=cv2.BORDER_CONSTANT, p=1),
            A.SafeRotate(angle_range=(angle, angle), border_mode=cv2.BORDER_WRAP, p=1),
        ],
        keypoint_params=A.KeypointParams("xy", label_fields=["tags"], remove_invisible=False),
    )
    image = np.zeros((8, 64, 3), np.uint8)
    points = np.array([[0, 1e38], [1, 1]], np.float32)
    standalone = pipeline(image=image, keypoints=points[1:], tags=["keep"])
    with pytest.warns(UserWarning, match="SafeRotate"):
        result = pipeline(image=image, keypoints=points, tags=["far", "keep"])

    assert result["keypoints"].dtype == np.float32
    assert np.isfinite(result["keypoints"]).all()
    np.testing.assert_array_equal(result["keypoints"], standalone["keypoints"])
    assert list(result["tags"]) == ["keep"]


@pytest.mark.parametrize(
    ("coord_format", "point"),
    [("xy", [0, 1e39]), ("yx", [1e39, 0]), ("xyz", [1, 1, 1e39])],
)
def test_keypoint_conversion_respects_numpy_overflow_policy(coord_format: str, point: list[float]) -> None:
    points = np.array([point], np.float64)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        convert_keypoints_to_albumentations(points, coord_format, (8, 64))


@pytest.mark.parametrize(
    "transforms",
    [
        [A.NoOp(p=1)],
        [A.NoOp(p=1), A.SafeRotate(angle_range=(0, 0), border_mode=cv2.BORDER_WRAP, p=1)],
        [A.SafeRotate(border_mode=cv2.BORDER_WRAP, p=0)],
        [A.SafeRotate(angle_range=(0, 0), border_mode=cv2.BORDER_CONSTANT, p=1)],
        [A.SafeRotate(angle_range=(0, 0), border_mode=cv2.BORDER_REPLICATE, p=1)],
    ],
)
@pytest.mark.parametrize(("coord_format", "point"), [("xy", [0, 1e39]), ("xyz", [1, 1, 1e39])])
def test_unrelated_transforms_respect_keypoint_overflow_policy(
    transforms: list[A.DualTransform], coord_format: str, point: list[float]
) -> None:
    params = A.KeypointParams(coord_format, remove_invisible=coord_format == "xyz")
    pipe = A.Compose(transforms, keypoint_params=params, seed=137)
    image = np.zeros((8, 64, 3), np.uint8)
    points = np.array([point], np.float64)
    with np.errstate(over="raise"):
        with pytest.raises(FloatingPointError):
            pipe(image=image, keypoints=points)
        # A failed conversion must leave the processor ready for the next sample.
        valid = points / 10
        result = pipe(image=image, keypoints=valid)
        np.testing.assert_array_equal(result["keypoints"], valid.astype(np.float32))
        np.testing.assert_array_equal(points, [point])


@pytest.mark.parametrize("coord_format", ["xya", "xys"])
def test_safe_rotate_preserves_nonspatial_overflow_policy(coord_format: str) -> None:
    pipe = A.Compose(
        [A.SafeRotate(angle_range=(0, 0), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=A.KeypointParams(coord_format, remove_invisible=False),
    )
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        pipe(image=np.zeros((8, 64, 3), np.uint8), keypoints=np.array([[1, 1, 1e39]], np.float64))


@pytest.mark.parametrize("use_labels", [False, True])
def test_safe_rotate_drops_float64_coordinates_beyond_float32_without_error(use_labels: bool) -> None:
    keypoint_params = (
        A.KeypointParams("xy", remove_invisible=False, label_fields=["tags"])
        if use_labels
        else A.KeypointParams("xy", remove_invisible=False)
    )
    transform = A.Compose(
        [A.SafeRotate(angle_range=(90, 90), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=keypoint_params,
    )
    image = np.zeros((8, 64, 3), np.uint8)
    labels = {"tags": ["far", "keep"]} if use_labels else {}

    # y = 1e38 fits in float32 but overflows after the 90-degree scaling factor of 8.
    points_scaled = np.array([[0, 1e38], [1, 1]], np.float64)
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        result_scaled = transform(image=image, keypoints=points_scaled, **labels)
    assert result_scaled["keypoints"].dtype == np.float64
    assert np.isfinite(result_scaled["keypoints"]).all()
    np.testing.assert_array_equal(result_scaled["keypoints"], [[3.5, 7.4375], [11.5, 7.3125]])
    if use_labels:
        assert list(result_scaled["tags"]) == ["far", "keep"]

    # y = 1e39 exceeds float32 on entry; strict errstate must recover both with and without labels.
    points_overflow = np.array([[0, 1e39], [1, 1]], np.float64)
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        result_overflow = transform(image=image, keypoints=points_overflow, **labels)
    assert result_overflow["keypoints"].dtype == np.float64
    assert np.isfinite(result_overflow["keypoints"]).all()
    np.testing.assert_array_equal(result_overflow["keypoints"], [[11.5, 7.3125]])
    if use_labels:
        assert list(result_overflow["tags"]) == ["keep"]


@pytest.mark.parametrize("coord_format", ["xy", "yx"])
@pytest.mark.parametrize("use_labels", [False, True])
@pytest.mark.parametrize("over_mode", ["warn", "raise"])
def test_safe_rotate_float64_overflow_respects_remove_invisible_validation(
    coord_format: str, use_labels: bool, over_mode: str
) -> None:
    params = (
        A.KeypointParams(coord_format, remove_invisible=True, label_fields=["tags"])
        if use_labels
        else A.KeypointParams(coord_format, remove_invisible=True)
    )
    transform = A.Compose(
        [A.SafeRotate(angle_range=(90, 90), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=params,
    )
    points = (
        np.array([[1e39, 0], [1, 1]], np.float64) if coord_format == "yx" else np.array([[0, 1e39], [1, 1]], np.float64)
    )
    labels = {"tags": ["far", "keep"]} if use_labels else {}
    with np.errstate(over=over_mode, invalid=over_mode), pytest.raises(ValueError):
        transform(image=np.zeros((8, 64, 3), np.uint8), keypoints=points, **labels)


def test_safe_rotate_xyz_in_bounds_z_overflow_recovers_with_remove_invisible_true() -> None:
    transform = A.Compose(
        [A.SafeRotate(angle_range=(0, 0), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=A.KeypointParams("xyz", remove_invisible=True),
    )
    points = np.array([[1, 1, 1e39], [2, 2, 3]], np.float64)
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        out = transform(volume=np.zeros((5, 8, 64, 1), np.uint8), keypoints=points)["keypoints"]
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [[2, 2, 3]])


@pytest.mark.parametrize("use_labels", [False, True])
def test_safe_rotate_float64_overflow_recovers_under_default_errstate(use_labels: bool) -> None:
    params = (
        A.KeypointParams("xy", remove_invisible=False, label_fields=["tags"])
        if use_labels
        else A.KeypointParams("xy", remove_invisible=False)
    )
    transform = A.Compose(
        [A.SafeRotate(angle_range=(90, 90), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=params,
    )
    points = np.array([[0, 1e39], [1, 1]], np.float64)
    labels = {"tags": ["far", "keep"]} if use_labels else {}
    with np.errstate(over="warn", invalid="warn"), pytest.warns(UserWarning, match="SafeRotate"):
        out = transform(image=np.zeros((8, 64, 3), np.uint8), keypoints=points, **labels)
    assert out["keypoints"].dtype == np.float64
    assert np.isfinite(out["keypoints"]).all()
    np.testing.assert_array_equal(out["keypoints"], [[11.5, 7.3125]])
    if use_labels:
        assert list(out["tags"]) == ["keep"]


@pytest.mark.parametrize("coord_format", ["xy", "yx", "xya", "xys", "xyas", "xysa", "xyz"])
@pytest.mark.parametrize("border_mode", _MODES)
@pytest.mark.parametrize("angle", [0, 90])
def test_safe_rotate_float64_overflow_without_labels_across_formats(
    coord_format: str, border_mode: int, angle: float
) -> None:
    transform = A.Compose(
        [A.SafeRotate(angle_range=(angle, angle), border_mode=border_mode, p=1)],
        keypoint_params=A.KeypointParams(coord_format, remove_invisible=False),
    )
    image = np.zeros((8, 64, 3), np.uint8)
    width = len(coord_format)
    points = np.ones((2, width), np.float64)
    # Place 1e39 in the y coordinate column (0 for yx, 1 for all xy* formats) and 0 in x.
    y_col = 0 if coord_format == "yx" else 1
    x_col = 1 - y_col
    points[0, x_col] = 0.0
    points[0, y_col] = 1e39
    standalone = transform(image=image, keypoints=points[1:])
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        result = transform(image=image, keypoints=points)

    assert result["keypoints"].dtype == np.float64
    assert np.isfinite(result["keypoints"]).all()
    np.testing.assert_array_equal(result["keypoints"], standalone["keypoints"])


@pytest.mark.parametrize("target_kind", ["image", "volume"])
@pytest.mark.parametrize("border_mode", _MODES)
@pytest.mark.parametrize("angle", [0, 1e-10, 30.5, 180])
@pytest.mark.parametrize("z_value", [-1e39, 1e39])
@pytest.mark.parametrize("use_labels", [False, True])
def test_safe_rotate_xyz_overflow(
    target_kind: str, border_mode: int, angle: float, z_value: float, use_labels: bool
) -> None:
    params = (
        A.KeypointParams("xyz", remove_invisible=False, label_fields=["tags"])
        if use_labels
        else A.KeypointParams("xyz", remove_invisible=False)
    )
    transform = A.ReplayCompose(
        [A.SafeRotate(angle_range=(angle, angle), border_mode=border_mode, p=1)],
        keypoint_params=params,
    )
    spatial = (
        {"volume": np.zeros((5, 8, 64, 1), np.uint8)}
        if target_kind == "volume"
        else {"image": np.zeros((8, 64, 3), np.uint8)}
    )
    points = np.array([[1, 1, z_value], [2, 2, 3]], np.float64)
    labels = {"tags": ["far", "ok"]} if use_labels else {}
    standalone = transform(**spatial, keypoints=points[1:], **({"tags": ["ok"]} if use_labels else {}))
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        result = transform(**spatial, keypoints=points, **labels)

    record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"]), allow_nan=False))
    fresh_spatial = {key: value.copy() for key, value in spatial.items()}
    fresh_labels = {"tags": list(labels["tags"])} if use_labels else {}
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        replay = A.ReplayCompose.replay(record, **fresh_spatial, keypoints=points.copy(), **fresh_labels)

    for output in (result, replay):
        assert output["keypoints"].dtype == np.float64
        assert np.isfinite(output["keypoints"]).all()
        np.testing.assert_array_equal(output["keypoints"], standalone["keypoints"])
        if use_labels:
            assert list(output["tags"]) == list(standalone["tags"])
    followup = {key: result[key] for key in (*spatial, "keypoints", *labels)}
    A.Compose([A.NoOp(p=1)], keypoint_params=params)(**followup)


def test_safe_rotate_xyz_overflow_empty_and_controls() -> None:
    params = A.KeypointParams("xyz", remove_invisible=False, label_fields=["tags"])
    transform = A.Compose(
        [A.SafeRotate(angle_range=(0, 0), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=params,
    )
    volume = np.zeros((5, 8, 64, 1), np.uint8)
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        empty = transform(volume=volume, keypoints=np.array([[1, 1, 1e39]], np.float64), tags=["far"])
    assert empty["keypoints"].shape == (0, 3)
    assert list(empty["tags"]) == []

    max_float32 = float(np.finfo(np.float32).max)
    with np.errstate(over="raise", invalid="raise"):
        retained = transform(volume=volume, keypoints=np.array([[1, 1, max_float32]], np.float64), tags=["max"])
    np.testing.assert_array_equal(retained["keypoints"], [[1, 1, max_float32]])
    assert list(retained["tags"]) == ["max"]

    # An arbitrary extra metadata column in xy must not drop a row with finite spatial coordinates.
    xy_transform = A.Compose(
        [A.SafeRotate(angle_range=(0, 0), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False),
    )
    extra_point = np.array([[1, 1, 1e39]], np.float64)
    with np.errstate(over="raise", invalid="raise"):
        kept = xy_transform(image=np.zeros((8, 64, 3), np.uint8), keypoints=extra_point)["keypoints"]
    assert kept.shape == (1, 3)
    np.testing.assert_array_equal(kept[:, :2], [[1, 1]])


def test_safe_rotate_large_float64_neighbor_keeps_pixel_rounding() -> None:
    transform = A.Compose(
        [A.SafeRotate(angle_range=(30.900868, 30.900868), border_mode=cv2.BORDER_WRAP, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False, label_fields=["tags"]),
    )
    points = np.array([[3.1180344, -0.5], [1, 1e39]], np.float64)
    image = np.zeros((2, 5, 3), np.uint8)
    alone = transform(image=image, keypoints=points[:1], tags=["edge"])
    with pytest.warns(UserWarning, match="SafeRotate"):
        together = transform(image=image, keypoints=points, tags=["edge", "far"])

    assert together["keypoints"].dtype == np.float64
    assert np.isfinite(together["keypoints"]).all()
    np.testing.assert_array_equal(alone["keypoints"][-1], [4.5, 1.5])
    np.testing.assert_array_equal(together["keypoints"][np.equal(together["tags"], "edge")], alone["keypoints"])


@pytest.mark.parametrize("border_mode", _MODES)
def test_safe_rotate_crop_is_independent_of_distant_float64_neighbor_without_labels(border_mode: int) -> None:
    pipeline = A.Compose(
        [
            A.Crop(x_min=4, y_min=0, x_max=6, y_max=3, p=1),
            A.SafeRotate(angle_range=(180, 180), border_mode=border_mode, p=1),
        ],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False),
    )
    image = np.zeros((3, 6, 3), np.uint8)
    points = np.array([[3.5000001, 1], [1, 2**62]], np.float64)

    def keypoint_rows(values: np.ndarray) -> tuple[np.dtype[Any], Counter[tuple[float, ...]]]:
        out = pipeline(image=image, keypoints=values.copy())["keypoints"]
        return out.dtype, Counter(map(tuple, out))

    dtype_together, rows_together = keypoint_rows(points)
    _, rows_first = keypoint_rows(points[:1])
    _, rows_second = keypoint_rows(points[1:])
    assert dtype_together == np.float64
    assert rows_together == rows_first + rows_second


@pytest.mark.parametrize("remove_invisible", [True, False])
def test_safe_rotate_pad_is_independent_of_extra_column_magnitude(remove_invisible: bool) -> None:
    pipeline = A.Compose(
        [
            A.SafeRotate(angle_range=(180, 180), border_mode=cv2.BORDER_WRAP, p=1),
            A.Pad(padding=(1, 0, 0, 0), border_mode=cv2.BORDER_WRAP, p=1),
        ],
        keypoint_params=A.KeypointParams("xy", remove_invisible=remove_invisible),
    )
    image = np.zeros((3, 5, 3), np.uint8)
    outputs = []
    for extra_value in (0, 2**62):
        point = np.array([[0.5 + 2**-22, 1, extra_value]], np.float64)
        out = pipeline(image=image, keypoints=point)["keypoints"]
        assert out.dtype == np.float64
        outputs.append(out[:, :2])

    np.testing.assert_array_equal(outputs[0], [[-0.5, 1.0], [4.5, 1.0]])
    np.testing.assert_array_equal(outputs[1], outputs[0])


@pytest.mark.parametrize("border_mode", _MODES)
def test_border_copies_of_a_one_pixel_axis(border_mode: int) -> None:
    result = A.Compose(
        [A.Pad(padding=(3, 0), border_mode=border_mode, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )(
        image=np.full((5, 1, 1), 255, dtype=np.uint8),
        bboxes=np.array([[0, 1, 1, 3]], dtype=np.float32),
        keypoints=np.array([[0, 2]], dtype=np.float32),
    )

    np.testing.assert_allclose(sorted(result["bboxes"][:, 0].tolist()), range(7), atol=1e-4)
    np.testing.assert_allclose(sorted(result["keypoints"][:, 0].tolist()), range(7), atol=1e-4)


@pytest.mark.parametrize("border_mode", [cv2.BORDER_REFLECT_101, cv2.BORDER_REFLECT])
@pytest.mark.parametrize(
    ("transform_class", "kwargs"),
    [(A.Pad, {"padding": (10, 10, 0, 0)}), (A.Affine, {"translate_px": {"x": (10, 10), "y": (10, 10)}})],
)
def test_reflected_keypoint_copies_mirror_angles_like_flips(
    transform_class: type[A.DualTransform],
    kwargs: dict[str, Any],
    border_mode: int,
) -> None:
    def apply(*transforms: A.DualTransform) -> np.ndarray:
        pipeline = A.Compose(list(transforms), keypoint_params=A.KeypointParams(coord_format="xya"))
        image = np.zeros((20, 20, 1), dtype=np.uint8)
        return pipeline(image=image, keypoints=np.array([[4, 5, 30]], dtype=np.float32))["keypoints"]

    keypoints = apply(transform_class(**kwargs, border_mode=border_mode, p=1.0))

    # Sorted by (y, x): mirrored in both axes, vertically, horizontally, then the source point.
    angles = keypoints[np.lexsort((keypoints[:, 0], keypoints[:, 1])), 2]
    expected = [
        apply(A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0))[0, 2],
        apply(A.VerticalFlip(p=1.0))[0, 2],
        apply(A.HorizontalFlip(p=1.0))[0, 2],
        30,
    ]
    np.testing.assert_allclose(angles, expected, atol=1e-4)


def test_flip_keypoints_keeps_fractional_angles_for_integer_input() -> None:
    keypoints = np.array([[10, 20, 0, 1, 1]], dtype=np.int64)

    flipped = fgeometric.flip_keypoints(keypoints, flip_horizontal=True, image_shape=(100, 100))

    np.testing.assert_allclose(flipped, [[90, 20, 0, np.pi - 1, 1]])


def test_crop_and_pad_does_not_copy_annotations_that_the_crop_removed() -> None:
    pipeline = A.Compose(
        [A.CropAndPad(px=(0, 50, 0, -50), border_mode=cv2.BORDER_WRAP, keep_size=False, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )
    image = np.zeros((100, 100, 1), dtype=np.uint8)

    # The first box and keypoint lie in the left half, which the crop removes; the others stay in the right half.
    result = pipeline(
        image=image,
        bboxes=np.array([[10, 10, 20, 20], [60, 10, 70, 20]], dtype=np.float32),
        keypoints=np.array([[15, 15], [70, 15]], dtype=np.float32),
    )

    np.testing.assert_allclose(sorted(result["bboxes"][:, 0]), [10, 60], atol=1e-3)
    np.testing.assert_allclose(sorted(result["keypoints"][:, 0]), [20, 70], atol=1e-3)


def test_crop_and_pad_does_not_copy_oriented_boxes_whose_polygon_misses_the_crop() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[0.42, 0.475, 0.54, 0.485, -45.0]])

    def run(border_mode: int) -> np.ndarray:
        transform = A.Compose(
            [A.CropAndPad(px=(-50, 50, 50, -50), border_mode=border_mode, keep_size=False, p=1.0)],
            bbox_params=A.BboxParams(coord_format="albumentations", bbox_type="obb", label_fields=["labels"]),
            seed=0,
        )
        return transform(image=image, bboxes=boxes, labels=[0])["bboxes"]

    np.testing.assert_allclose(run(cv2.BORDER_WRAP), run(cv2.BORDER_CONSTANT))


def test_crop_and_pad_does_not_copy_an_unbound_keypoint_that_the_crop_removed_when_boxes_are_bound() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    result = A.Compose(
        [A.CropAndPad(px=(0, 50, 0, -50), border_mode=cv2.BORDER_WRAP, keep_size=False, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=["mask", "bboxes"],
        seed=0,
    )(
        image=image,
        instances=[
            {
                "mask": np.zeros((100, 100), np.uint8),
                "bbox": np.array([60, 10, 70, 20], np.float32),
                "bbox_labels": {"labels": 0},
            }
        ],
        keypoints=np.array([[15.0, 15.0], [70.0, 15.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(sorted(result["keypoints"][:, 0]), [20, 70], atol=1e-3)


def test_crop_and_pad_keeps_the_order_of_unbound_keypoints_when_boxes_are_bound() -> None:
    result = A.Compose(
        [A.CropAndPad(px=(0, 1, 0, -50), border_mode=cv2.BORDER_WRAP, keep_size=False, p=1.0)],
        keypoint_params=A.KeypointParams(coord_format="xys"),
        seed=0,
    )(image=np.zeros((100, 100, 3), dtype=np.uint8), keypoints=np.array([[70, 15, 3], [80, 15, 1]], dtype=np.float32))
    np.testing.assert_allclose(result["keypoints"], [[20, 15, 3], [30, 15, 1]], atol=1e-3)


def test_crop_and_pad_leaves_no_keypoint_copies_for_an_instance_that_the_crop_removed() -> None:
    def instance(x_min: int, label: str) -> dict[str, Any]:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:20, x_min : x_min + 10] = 1
        return {
            "mask": mask,
            "bbox": np.array([x_min, 10, x_min + 10, 20], dtype=np.float32),
            "bbox_labels": {"label": label},
            "keypoints": np.array([[x_min + 5, 15]], dtype=np.float32),
            "keypoint_labels": {"point": [label]},
        }

    result = A.Compose(
        [A.CropAndPad(px=(0, 50, 0, -50), border_mode=cv2.BORDER_WRAP, keep_size=False, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["label"]),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["point"]),
        instance_binding=["mask", "bboxes", "keypoints"],
        seed=0,
    )(image=np.zeros((100, 100, 3), dtype=np.uint8), instances=[instance(10, "removed"), instance(60, "kept")])

    assert {item["bbox_labels"]["label"] for item in result["instances"]} == {"kept"}
    assert all(len(item["keypoints"]) == 1 for item in result["instances"])


def test_crop_and_pad_keeps_the_order_of_unbound_keypoints_when_the_crop_removes_some() -> None:
    result = A.Compose(
        [A.CropAndPad(px=(0, 1, 0, -50), border_mode=cv2.BORDER_WRAP, keep_size=False, p=1.0)],
        keypoint_params=A.KeypointParams(coord_format="xy", remove_invisible=False),
        seed=0,
    )(image=np.zeros((100, 100, 3), dtype=np.uint8), keypoints=np.array([[15, 15], [70, 15]], dtype=np.float32))
    np.testing.assert_allclose(result["keypoints"], [[-35, 15], [20, 15]], atol=1e-3)


@pytest.mark.parametrize("border_mode", [cv2.BORDER_WRAP, cv2.BORDER_REFLECT, cv2.BORDER_REFLECT_101])
def test_border_tile_ignores_rounding_noise_on_a_tile_boundary(border_mode: int) -> None:
    transform = A.CropAndPad(px=10, border_mode=border_mode, p=1.0)
    noisy_boundaries = np.array([-0.5, 99.5]) - 3.6e-15  # an inverted resize matrix lands this close to a boundary
    np.testing.assert_array_equal(transform._border_tile(noisy_boundaries, 100), [0, 1])
    np.testing.assert_array_equal(transform._border_tile(np.array([-0.6, 99.4]), 100), [-1, 0])


def test_pad_keypoints_gives_no_copies_to_excluded_rows_when_copies_get_instance_ids() -> None:
    keypoints = np.array([[15, 15, 0, 0, 0], [70, 15, 0, 0, 1]], dtype=np.float32)
    result = fgeometric.pad_keypoints(
        keypoints,
        0,
        0,
        0,
        50,
        cv2.BORDER_WRAP,
        image_shape=(100, 100),
        copy_id_stride=2,
        copied=np.array([False, True]),
    )
    parents = np.where(result[:, -1] < 0, -result[:, -1] - 1, result[:, -1]) % 2
    assert 0 in parents[result[:, -1] >= 0]
    assert 0 not in parents[result[:, -1] < 0]


@pytest.mark.parametrize("border_mode", [cv2.BORDER_CONSTANT, cv2.BORDER_REFLECT_101])
def test_pixel_target_name_remapped_to_keypoints_still_transforms(border_mode: int) -> None:
    """The pixel-only shortcut follows additional targets, not input names."""
    image = np.zeros((10, 10, 3), np.uint8)
    pipeline = A.Compose([A.Pad(2, border_mode=border_mode, p=1)], additional_targets={"mask": "keypoints"}, seed=0)
    pipeline_result = pipeline(image=image, mask=np.array([[3.0, 4.0, 0.0, 0.0, 0.0]], np.float32))

    np.testing.assert_array_equal(pipeline_result["mask"][0, :2], [5.0, 6.0])


def test_chained_alias_to_keypoints_still_transforms() -> None:
    transform = A.Pad(2, p=1)
    transform.add_targets({"mask": "keypoints", "extra": "mask"})
    padded = transform(image=np.zeros((10, 10, 3), np.uint8), extra=np.array([[3.0, 4.0, 0.0, 0.0, 0.0]], np.float32))

    np.testing.assert_array_equal(padded["extra"][0, :2], [5.0, 6.0])


@pytest.mark.parametrize(
    "transform",
    [
        A.Pad(10, border_mode=cv2.BORDER_REFLECT_101, p=1),
        A.Affine(scale=(0.4, 0.4), border_mode=cv2.BORDER_REFLECT_101, p=1),
        A.PadIfNeeded(40, 40, border_mode=cv2.BORDER_REFLECT_101, p=1),
        A.RandomCrop(40, 40, pad_if_needed=True, border_mode=cv2.BORDER_REFLECT_101, p=1),
        A.Rotate(angle_range=(30, 30), border_mode=cv2.BORDER_REFLECT_101, p=1),
    ],
    ids=lambda transform: type(transform).__name__,
)
def test_bound_box_copies_leave_unbound_keypoint_labels(transform: A.DualTransform) -> None:
    pipeline = A.Compose(
        [transform],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["keypoint_labels"]),
        instance_binding=["bboxes", "masks"],
        seed=0,
    )
    mask = np.zeros((20, 20), np.uint8)
    mask[2:8, 2:8] = 1

    transformed = pipeline(
        image=np.zeros((20, 20, 3), np.uint8),
        instances=[{"bbox": np.array([2, 2, 8, 8], np.float32), "mask": mask}],
        keypoints=np.array([[3, 3], [12, 12]], np.float32),
        keypoint_labels=np.array([7, 9]),
    )

    assert set(np.asarray(transformed["keypoint_labels"]).tolist()) == {7, 9}


@pytest.mark.parametrize("inner_fails", [False, True])
def test_nested_pad_call_keeps_the_outer_copy_ids(inner_fails: bool) -> None:
    class InnerPad(A.Pad):
        def apply_to_bboxes(self, *args: object, **params: object) -> np.ndarray:
            if inner_fails:
                raise RuntimeError
            return super().apply_to_bboxes(*args, **params)

    class PadCallingPad(A.Pad):
        def apply(self, img: np.ndarray, *args: object, **params: object) -> np.ndarray:
            boxes = np.array([[0.1, 0.1, 0.4, 0.4, 0.0], [0.5, 0.5, 0.9, 0.9, 0.0]])
            with contextlib.suppress(RuntimeError):
                InnerPad(2, border_mode=cv2.BORDER_REFLECT_101, p=1)(image=img, bboxes=boxes)
            return super().apply(img, *args, **params)

    mask = np.zeros((20, 20), np.uint8)
    mask[2:8, 2:8] = 1
    instances = [{"bbox": np.array([2, 2, 8, 8], np.float32), "mask": mask}]

    outputs = [
        A.Compose(
            [pad(10, border_mode=cv2.BORDER_REFLECT_101, p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["bboxes", "masks"],
        )(image=np.zeros((20, 20, 3), np.uint8), instances=instances)["instances"]
        for pad in (A.Pad, PadCallingPad)
    ]

    assert len(outputs[0]) == len(outputs[1]) > 1
    for expected, actual in zip(*outputs, strict=True):
        np.testing.assert_array_equal(actual["bbox"], expected["bbox"])
        np.testing.assert_array_equal(actual["mask"], expected["mask"])


_DIRECT_PADS = ("pad", "needed", "crop_and_pad")
_REFLECT = cv2.BORDER_REFLECT_101


def _edge_pad(route: str, mode: int = _REFLECT) -> A.DualTransform:
    if route == "pad":
        return A.Pad(padding=(0, 7, 0, 0), border_mode=mode, p=1)
    if route == "needed":
        return A.PadIfNeeded(min_height=15, min_width=8, position="bottom_left", border_mode=mode, p=1)
    if route == "before_crop":
        return A.Crop(
            x_min=0, y_min=1, x_max=8, y_max=15, pad_if_needed=True, pad_position="top_left", border_mode=mode, p=1
        )
    if route == "exclude":
        return A.CropAndPad(px=(8, 0, -1, 0), keep_size=False, border_mode=mode, p=1)
    assert route == "crop_and_pad"
    return A.CropAndPad(px=(7, 0, 0, 0), keep_size=False, border_mode=mode, p=1)


def _ramp(height: int = 8) -> np.ndarray:
    return np.arange(height * 8, dtype=np.uint8).reshape(height, 8)


def _assert_points(actual: np.ndarray, expected: list[list[float]] | np.ndarray) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    ("route", "remove"), [(name, flag) for name in _DIRECT_PADS for flag in (True, False)] + [("two_step", True)]
)
@pytest.mark.parametrize("ys", [(6.9,), (7.0,), (6.9, 7.0)])
def test_reflect101_padding_public(route: str, remove: bool, ys: tuple[float, ...]) -> None:
    transforms = (
        [
            A.Pad(padding=(0, 8, 0, 0), border_mode=_REFLECT, p=1),
            A.Crop(x_min=0, y_min=1, x_max=8, y_max=16, p=1),
        ]
        if route == "two_step"
        else [_edge_pad(route)]
    )
    joint = len(ys) == 2
    pipeline = A.Compose(
        transforms,
        keypoint_params=A.KeypointParams("xy", remove_invisible=remove, label_fields=["ids"] if joint else None),
    )
    points = np.array([[4, y] for y in ys], np.float32)
    result = pipeline(image=_ramp(), keypoints=points, **({"ids": [11, 22]} if joint else {}))
    np.testing.assert_array_equal(result["image"], np.pad(_ramp(), ((7, 0), (0, 0)), mode="reflect"))
    values = {6.9: [-0.1, 0.1, 13.9], 7.0: [0, 0, 14]}
    _assert_points(result["keypoints"], [[4, values[y][tile]] for tile in range(3) for y in ys])
    if joint:
        np.testing.assert_array_equal(result["ids"], [11, 22] * 3)


def test_reflect101_padding_pixel_and_box_centers() -> None:
    image = np.zeros((8, 8), np.uint8)
    image[6, 4] = 1
    pipeline = A.Compose(
        [_edge_pad("pad")],
        seed=137,
        keypoint_params=A.KeypointParams("xy"),
        bbox_params=A.BboxParams("pascal_voc"),
    )
    result = pipeline(
        image=image, keypoints=np.array([[4, 6]], np.float32), bboxes=np.array([[4, 6, 5, 7]], np.float32)
    )
    centers = np.array([[4, 1], [4, 13]])
    np.testing.assert_array_equal(np.argwhere(result["image"])[:, ::-1], centers)
    np.testing.assert_array_equal(result["keypoints"], centers)
    boxes = result["bboxes"]
    _assert_points((boxes[:, :2] + boxes[:, 2:]) / 2, centers + 0.5)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    ("top", "bottom", "ys", "ordered"),
    [
        (6, 0, [6.9, 7], [12.9, 13]),
        (8, 0, [6.9, 7], [0.9, 1, 1.1, 1, 14.9, 15]),
        (0, 7, [0.1, 0], [0.1, 0, 13.9, 14, 14.1, 14]),
    ],
)
def test_reflect101_padding_sides(
    transpose: bool, top: int, bottom: int, ys: list[float], ordered: list[float]
) -> None:
    image = _ramp()[:, :5]
    padding = (top, 0, bottom, 0) if transpose else (0, top, 0, bottom)
    points = np.array([[4, y] for y in ys], np.float32)
    pipeline = A.Compose(
        [A.Pad(padding=padding, border_mode=_REFLECT, p=1)],
        keypoint_params=A.KeypointParams("xy", label_fields=["ids"]),
    )
    result = pipeline(
        image=image.T if transpose else image, keypoints=points[:, ::-1] if transpose else points, ids=[11, 22]
    )
    expected = np.pad(image, ((top, bottom), (0, 0)), mode="reflect")
    np.testing.assert_array_equal(result["image"], expected.T if transpose else expected)
    np.testing.assert_array_equal(result["ids"], [11, 22] * (len(ordered) // 2))
    _assert_points(result["keypoints"], [[y, 4] if transpose else [4, y] for y in ordered])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reflect101_padding_closed_endpoints(dtype: type[np.floating]) -> None:
    def pad(y: float, top: int, height: int = 8) -> np.ndarray:
        point = np.array([[4, y, 0, 0, 1]], dtype)
        return fgeometric.pad_keypoints(point, top, 0, 0, 0, _REFLECT, (height, 8))[:, 1]

    delta = np.spacing(dtype(6.5))
    np.testing.assert_array_equal(pad(np.nextafter(dtype(6.5), dtype(0)), 7), [0.5 + delta, 13.5])
    np.testing.assert_array_equal(pad(6.5, 7), [-0.5, 0.5, 13.5])
    np.testing.assert_array_equal(pad(np.nextafter(dtype(6.5), dtype(8)), 7), [-0.5 + delta, 0.5 - delta, 13.5])
    np.testing.assert_array_equal(pad(7.5, 6), [-0.5, 13.5])
    np.testing.assert_array_equal(pad(np.nextafter(dtype(7.5), dtype(0)), 6), [13.5])
    np.testing.assert_array_equal(pad(0, 14), [0, 0, 14, 14])
    np.testing.assert_array_equal(pad(-0.5, 1, 2), [-0.5, 1.5, 0.5])


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("left", [0, 7])
@pytest.mark.parametrize(
    ("dtype", "delta", "public"), [(np.float32, 2**-21, False), (np.float64, 2**-50, False), (np.float32, 2**-21, True)]
)
def test_reflect101_padding_unchanged_extent(
    transpose: bool, left: int, dtype: type[np.floating], delta: float, public: bool
) -> None:
    edge = dtype(5.5)
    ys = [np.nextafter(edge, dtype(0)), edge, np.nextafter(edge, dtype(8))]
    rows = np.array([[7, y, 0, 0, 1, tag] for tag, y in enumerate(ys, 1)], dtype)
    xpad, ypad = (8, left) if transpose else (left, 8)
    if transpose:
        rows[:, :2] = rows[:, 1::-1]
    if public:
        pipeline = A.Compose(
            [A.Pad(padding=(xpad, ypad, 0, 0), border_mode=_REFLECT, p=1)],
            keypoint_params=A.KeypointParams("xy", label_fields=["ids"]),
        )
        result = pipeline(image=_ramp(), keypoints=rows[:, :2], ids=[1, 2, 3])
        actual = np.column_stack((result["keypoints"], result["ids"]))
    else:
        actual = fgeometric.pad_keypoints(rows, ypad, 0, xpad, 0, _REFLECT, (8, 8))[:, [0, 1, 5]]

    blocks = [
        [(-0.5, 2), (-0.5 + delta, 3)],
        [(2.5 + delta, 1), (2.5, 2), (2.5 - delta, 3)],
        [(13.5, 1), (13.5, 2), (13.5, 3)],
    ]
    xs = [0, 0, 14] if left else [7]
    expected = (
        [[y, x, tag] for x in xs for block in blocks for y, tag in block]
        if transpose
        else [[x, y, tag] for block in blocks for x in xs for y, tag in block]
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(("right", "expected"), [(4194304, [0]), (4194305, [0, 8388610, 8388610])])
def test_reflect101_padding_large_window(transpose: bool, right: int, expected: list[int]) -> None:
    # Both reflections land at 8388610. The smaller frame ends at 8388609.5, between adjacent float32 values.
    image = np.zeros((2, 4194306), np.uint8)
    padding = (0, 0, 0, right) if transpose else (0, 0, right, 0)
    pipeline = A.Compose(
        [A.Pad(padding=padding, border_mode=_REFLECT, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False),
    )
    result = pipeline(image=image.T if transpose else image, keypoints=np.zeros((1, 2), np.float32))
    points = result["keypoints"]
    assert points.dtype == np.float32
    np.testing.assert_array_equal(points, [[0, x] if transpose else [x, 0] for x in expected])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reflect101_padding_large_subwindow(dtype: type[np.floating]) -> None:
    # The copies of tag 22 at 8388608 and 8388612 lie just beyond opposite sides of the crop.
    rows = np.array([[0, 0, 0, 0, 1, 11], [2, 0, 0, 0, 1, 22]], dtype)
    result = fgeometric.pad_keypoints(
        rows, 0, 0, 0, 4194306, _REFLECT, (2, 4194306), visible_window=(8388609, 0, 8388612, 2)
    )
    assert result.dtype == dtype
    np.testing.assert_array_equal(result[:, [0, 5]], [[0, 11], [2, 22], [8388610, 11], [8388610, 11]])


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_reflect101_padding_source_precision(transpose: bool, dtype: type[np.floating]) -> None:
    # The source ends at 1025.5. Tag 11 may keep its original but cannot contribute to the new outer tile.
    rows = np.array([[0, 1026, 0, 0, 1, 11], [0, 1025, 0, 0, 1, 22]], dtype)
    if transpose:
        rows[:, :2] = rows[:, 1::-1]
    top, left, shape = (0, 1025, (2, 1026)) if transpose else (1025, 0, (1026, 2))
    result = fgeometric.pad_keypoints(rows, top, 0, left, 0, _REFLECT, shape)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[:, [0 if transpose else 1, 5]], [[0, 22], [0, 22], [2051, 11], [2050, 22]])


def test_reflect101_padding_orthogonal_source_precision() -> None:
    rows = np.array([[1026, 7, 0, 0, 1, 137]], np.float16)
    result = fgeometric.pad_keypoints(rows, 7, 0, 0, 1, _REFLECT, (8, 1026))
    np.testing.assert_array_equal(result[:, :2], [[1026, 0], [1024, 0], [1026, 14], [1024, 14]])


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_reflect101_padding_crop_precision(
    transpose: bool, dtype: type[np.floating], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The removed row is outside the crop ending at 1025.5. Both mirrors use existing grid tiles.
    rows = np.array([[0, 1026, 0, 0, 1, 137], [1, 1025, 0, 0, 1, 138]], dtype)
    if transpose:
        rows[:, :2] = rows[:, 1::-1]
    shape, result_shape = ((2, 1027), (2, 2052)) if transpose else ((1027, 2), (2052, 2))
    crop = (0, 0, 1026, 2) if transpose else (0, 0, 2, 1026)
    pads = (0, 0, 1026, 0) if transpose else (1026, 0, 0, 0)
    axis = 0 if transpose else 1
    masks = []
    pad = fgeometric.pad_keypoints

    def observe(*args: Any, **kwargs: Any) -> np.ndarray:
        masks.append(kwargs["copied"])
        return pad(*args, **kwargs)

    monkeypatch.setattr(fgeometric, "pad_keypoints", observe)
    for mode in (cv2.BORDER_REFLECT, cv2.BORDER_WRAP):
        fcrops.crop_and_pad_keypoints(rows, crop, pads, shape, result_shape, border_mode=mode)
        np.testing.assert_array_equal(masks.pop(), [dtype == np.float16, True])
    result = fcrops.crop_and_pad_keypoints(rows, crop, pads, shape, result_shape, border_mode=_REFLECT)
    np.testing.assert_array_equal(masks, [[False, True]])
    np.testing.assert_array_equal(result[:, [axis, 5]], [[1, 138], [1, 138], [2052, 137], [2051, 138]])
    # Without a preceding crop there is no eligibility mask on these tiles.
    direct = pad(rows[:1], *pads, _REFLECT, (crop[3], crop[2]))
    np.testing.assert_array_equal(direct[:, [axis, 5]], [[2, 137], [0, 137], [2052, 137]])
    bound = rows[:1].copy()
    bound[:, -1] = 0
    paired = fcrops.crop_and_pad_keypoints(
        bound, crop, pads, shape, result_shape, border_mode=_REFLECT, copy_id_stride=1
    )
    assert masks[-1] is None
    assert np.count_nonzero(paired[:, -1] < 0) == 2


@pytest.mark.parametrize("transpose", [False, True])
def test_reflect101_padding_crop_precision_public(transpose: bool) -> None:
    # The half-pixel upper bound rounds outward in float32. The second coordinate identifies the source.
    length = 8388610
    image = np.zeros((length + 1, 2) if transpose else (2, length + 1), np.uint8)
    points = np.array([[length, 0], [length - 1, 1]], np.float32)
    px = (length, 0, -1, 0) if transpose else (0, -1, 0, length)
    pipeline = A.Compose(
        [A.CropAndPad(px=px, keep_size=False, border_mode=_REFLECT, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False),
    )
    actual = pipeline(image=image, keypoints=points[:, ::-1].copy() if transpose else points)["keypoints"]
    expected = np.array([[1, 1], [1, 1], [16777220, 0], [16777220, 1]], np.float32)
    np.testing.assert_array_equal(actual, expected[:, ::-1] if transpose else expected)


def test_reflect101_padding_crop_precision_mixed() -> None:
    length = 8388610
    image = np.zeros((2, length + 1), np.uint8)
    instance = {"bbox": np.array([3, 0, 7, 2], np.float32), "keypoints": np.array([[4, 1]], np.float32)}

    def apply(**extra: np.ndarray) -> dict[str, Any]:
        pipeline = A.Compose(
            [A.CropAndPad(px=(0, -1, 0, length), keep_size=False, border_mode=_REFLECT, p=1)],
            keypoint_params=A.KeypointParams("xy", remove_invisible=False),
            bbox_params=A.BboxParams("pascal_voc"),
            instance_binding=["bboxes", "keypoints"],
            additional_targets={"spare": "keypoints"} if extra else {},
        )
        return pipeline(image=image, instances=[deepcopy(instance)], **extra)

    result = apply(spare=np.array([[length, 0]], np.float32))
    _assert_instances(result, apply())
    np.testing.assert_array_equal(result["spare"], [[16777220, 0]])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_reflect101_padding_crop_precision_lower_edge(
    dtype: type[np.floating], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Subtracting one in the input dtype rounds the predecessor onto the retained edge.
    edge = dtype(0.5)
    xs = [np.nextafter(edge, dtype(0)), edge, np.nextafter(edge, dtype(1))]
    rows = np.array([[x, 7, 0, 0, 1, tag] for x, tag in zip(xs, (11, 22, 33), strict=True)], dtype)
    rows.flags.writeable = False
    masks = []
    inside = fcrops._inside_image

    def observe(*args: Any, **kwargs: Any) -> np.ndarray:
        mask = inside(*args, **kwargs)
        masks.append(mask)
        return mask

    monkeypatch.setattr(fcrops, "_inside_image", observe)
    result = fcrops.crop_and_pad_keypoints(rows, (1, 0, 9, 8), (7, 0, 0, 0), (8, 9), (15, 8), border_mode=_REFLECT)
    np.testing.assert_array_equal(masks, [[False, True, True]])
    np.testing.assert_array_equal(result[:, 5], [22, 33, 22, 33, 11, 22, 33])
    np.testing.assert_array_equal(result[:, 1], [0, 0, 0, 0, 14, 14, 14])
    assert result.dtype == np.result_type(dtype, np.float32)
    assert not np.shares_memory(result, rows)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    ("origin", "right", "expected", "ids"),
    [
        (1, 6, [[-0.5, 0], [-0.5, 1], [13.5, 1]], [11, 22, 22]),
        (1, 7, [[-0.5, 0], [-0.5, 1], [14.5, 1], [13.5, 1]], [11, 22, 22, 22]),
        # Both source columns are exact float32 centers. Their crop origin is not.
        (16777217, 7, [[-1, 0], [7, 1], [7, 1]], [11, 22, 22]),
    ],
)
def test_reflect101_padding_crop_precision_nonzero_origin(
    transpose: bool, origin: int, right: int, expected: list[list[float]], ids: list[int]
) -> None:
    image = np.zeros((origin + 8, 2) if transpose else (2, origin + 8), np.uint8)
    horizontal = image.T if transpose else image
    horizontal[:, -9:] = np.arange(18, dtype=np.uint8).reshape(2, 9)
    points = np.array([[origin - 1, 0], [origin + 7, 1]], np.float32)
    if origin == 1:
        points[:, 0] = [np.nextafter(np.float32(0.5), np.float32(0)), 0.5]
    px = (-origin, 0, right, 0) if transpose else (0, right, 0, -origin)
    pipeline = A.Compose(
        [A.CropAndPad(px=px, keep_size=False, border_mode=_REFLECT, p=1)],
        keypoint_params=A.KeypointParams("xy", remove_invisible=False, label_fields=["ids"]),
    )
    raster = np.pad(horizontal[:, -8:], ((0, 0), (0, right)), mode="reflect")
    result = pipeline(image=image, keypoints=points[:, ::-1].copy() if transpose else points, ids=[11, 22])
    np.testing.assert_array_equal(result["image"], raster.T if transpose else raster)
    np.testing.assert_array_equal(result["ids"], ids)
    np.testing.assert_array_equal(result["keypoints"], np.array(expected)[:, ::-1] if transpose else expected)


@pytest.mark.parametrize(("dtype", "width"), [(np.float16, 2056), (np.float32, 16777220)])
def test_reflect101_padding_crop_precision_last_center(dtype: type[np.floating], width: int) -> None:
    # Cropping one column leaves a last center that cannot be stored in the input dtype.
    # It shares a pixel with its right reflection and has two more copies at the top.
    rows = np.array([[width, 7, 0, 0, 1, 137]], dtype)
    result = fcrops.crop_and_pad_keypoints(
        rows, (1, 0, width + 1, 8), (7, 0, 0, 1), (8, width + 1), (15, width + 1), border_mode=_REFLECT
    )
    expected = np.array([[width - 1, y, 137] for y in (0, 0, 0, 0, 14, 14)], np.float32)
    np.testing.assert_array_equal(result[:, [0, 1, 5]], expected)


def test_reflect101_padding_crop_precision_alias_replay() -> None:
    leaf = A.CropAndPad(px=(7, 0, 0, -1), keep_size=False, border_mode=_REFLECT, p=1)
    bound = _bound_pipeline(leaf, aliases=False)(**_bound_data(spare=None))
    data = _bound_data()
    data["spare"][0, 0] = np.nextafter(np.float32(0.5), np.float32(0))
    first = _bound_pipeline(deepcopy(leaf), replay=True)(**deepcopy(data))
    for result in (first, A.ReplayCompose.replay(_json_record(first), **deepcopy(data))):
        _assert_instances(result, bound)
        np.testing.assert_array_equal(result["spare"], [[-0.5, 14]])


def test_reflect101_padding_corner_angles() -> None:
    def apply(*transforms: A.DualTransform) -> np.ndarray:
        pipeline = A.Compose(list(transforms), keypoint_params=A.KeypointParams("xya"))
        return pipeline(image=_ramp()[:, :6], keypoints=np.array([[5, 7, 30]], np.float32))["keypoints"]

    horizontal, vertical = A.HorizontalFlip(p=1), A.VerticalFlip(p=1)
    original = apply(A.Pad(padding=0, border_mode=_REFLECT, p=1))
    _assert_points(original, [[5, 7, 30]])
    a, h, v, hv = (
        points[0, 2] for points in (original, apply(horizontal), apply(vertical), apply(horizontal, vertical))
    )
    actual = apply(A.Pad(padding=(5, 7, 0, 0), border_mode=_REFLECT, p=1))
    _assert_points(
        actual,
        [[0, 0, a], [0, 0, h], [10, 0, a], [0, 0, v], [0, 0, hv], [10, 0, v], [0, 14, a], [0, 14, h], [10, 14, a]],
    )


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("before", [False, True])
def test_reflect101_padding_zero_axis(transpose: bool, before: bool) -> None:
    shape = (8, 0) if transpose else (0, 8)
    side = (1, 0) if before else (0, 1)
    pads = (0, 0, *side) if transpose else (*side, 0, 0)
    axis = 0 if transpose else 1
    row = np.array([[4, 4, 0, 0, 1, 137]], np.float32)
    row[0, axis] = -0.5
    saved = row.copy()
    actual = fgeometric.pad_keypoints(row, *pads, _REFLECT, shape)
    assert actual.dtype == row.dtype and not np.shares_memory(row, actual)
    np.testing.assert_array_equal(actual[:, [axis, 5]], [[-0.5, 137], [0.5, 137]])
    masked = fgeometric.pad_keypoints(row, *pads, _REFLECT, shape, copied=np.array([False]))
    np.testing.assert_array_equal(masked[:, [axis, 5]], [[0.5 if before else -0.5, 137]])
    np.testing.assert_array_equal(row, saved)
    assert fgeometric.pad_keypoints(row[:0], *pads, _REFLECT, shape).shape == (0, 6)
    bound = row.copy()
    bound[:, -1] = 0
    paired = fgeometric.pad_keypoints(bound, *pads, _REFLECT, shape, copy_id_stride=1)
    np.testing.assert_array_equal(paired[:, -1] < 0, [before, not before])


def test_reflect101_padding_zero_axis_public() -> None:
    image = np.zeros((0, 8, 1), np.uint8)
    leaf = A.Pad(padding=(0, 1, 0, 0), border_mode=_REFLECT, p=1)
    row = np.array([[4, -0.5, 0, 0, 1, 137]], np.float32)
    result = leaf(image=image, keypoints=row)
    np.testing.assert_array_equal(result["keypoints"][:, [1, 5]], [[-0.5, 137], [0.5, 137]])
    pipeline = A.Compose([leaf], keypoint_params=A.KeypointParams("xy", remove_invisible=False))
    np.testing.assert_array_equal(pipeline(image=image, keypoints=row[:, :2])["keypoints"], [[4, -0.5], [4, 0.5]])


@pytest.mark.parametrize("transpose", [False, True])
def test_reflect101_padding_singleton(transpose: bool) -> None:
    image = _ramp()[:, :1]
    for left in (0, 2):
        padding = (7, left, 0, left) if transpose else (left, 7, left, 0)
        pipeline = A.Compose(
            [A.Pad(padding=padding, border_mode=_REFLECT, p=1)], keypoint_params=A.KeypointParams("xy")
        )
        result = pipeline(
            image=image.T if transpose else image, keypoints=np.array([[7, 0] if transpose else [0, 7]], np.float32)
        )
        xs = range(2 * left + 1)
        expected = [[y, x] for x in xs for y in [0, 0, 14]] if transpose else [[x, y] for y in [0, 0, 14] for x in xs]
        np.testing.assert_array_equal(result["keypoints"], expected)
        padded = np.pad(image, ((7, 0), (left, left)), mode="reflect")
        np.testing.assert_array_equal(result["image"], padded.T if transpose else padded)


@pytest.mark.parametrize(
    ("mode", "numpy_mode", "ys"),
    [
        (cv2.BORDER_WRAP, "wrap", [6, 14]),
        (cv2.BORDER_REFLECT, "symmetric", [14]),
        (cv2.BORDER_CONSTANT, "constant", [14]),
        (cv2.BORDER_REPLICATE, "edge", [14]),
    ],
)
def test_reflect101_padding_other_modes(mode: int, numpy_mode: str, ys: list[int]) -> None:
    pipeline = A.Compose([_edge_pad("pad", mode)], keypoint_params=A.KeypointParams("xy"))
    result = pipeline(image=_ramp(), keypoints=np.array([[4, 7]], np.float32))
    np.testing.assert_array_equal(result["image"], np.pad(_ramp(), ((7, 0), (0, 0)), mode=numpy_mode))
    np.testing.assert_array_equal(result["keypoints"], [[4, y] for y in ys])


@pytest.mark.parametrize("remove", [True, False])
def test_reflect101_padding_crop_windows(remove: bool) -> None:
    params = A.KeypointParams("xy", remove_invisible=remove, label_fields=["ids"])
    crop = A.CropAndPad(px=(7, 0, -1, 0), keep_size=False, border_mode=_REFLECT, p=1)
    result = A.Compose([crop], keypoint_params=params)(
        image=_ramp(9), keypoints=np.array([[4, 7], [4, 8]], np.float32), ids=[11, 22]
    )
    np.testing.assert_array_equal(result["image"], np.pad(_ramp(), ((7, 0), (0, 0)), mode="reflect"))
    np.testing.assert_array_equal(result["ids"], [11, 11, 11] if remove else [11, 11, 11, 22])
    np.testing.assert_array_equal(result["keypoints"], [[4, 0], [4, 0], [4, 14]] + ([] if remove else [[4, 15]]))
    result = A.Compose([_edge_pad("before_crop")], keypoint_params=params)(
        image=_ramp(), keypoints=np.array([[4, 0]], np.float32), ids=[11]
    )
    np.testing.assert_array_equal(result["image"], np.pad(_ramp(), ((0, 7), (0, 0)), mode="reflect")[1:])
    np.testing.assert_array_equal(result["keypoints"], ([] if remove else [[4, -1]]) + [[4, 13], [4, 13]])


def test_reflect101_padding_crop_and_resize() -> None:
    pad = A.CropAndPad(px=(7, 0, 0, 0), keep_size=True, border_mode=_REFLECT, p=1)
    result = A.Compose([pad], keypoint_params=A.KeypointParams("xy"))(
        image=_ramp(), keypoints=np.array([[4, 6.9], [4, 7]], np.float32)
    )
    _assert_points(result["keypoints"], [[4, (y + 0.5) * 8 / 15 - 0.5] for y in [-0.1, 0, 0.1, 0, 13.9, 14]])


def test_reflect101_padding_copy_mask_and_window() -> None:
    points = np.array([[4, 7, 0, 0, 1, 11], [4, 7, 0, 0, 1, 22]], np.float32)
    masked = fgeometric.pad_keypoints(points, 7, 0, 0, 0, _REFLECT, (8, 8), copied=np.array([True, False]))
    np.testing.assert_array_equal(masked[:, [1, 5]], [[0, 11], [0, 11], [14, 11], [14, 22]])
    cropped = fgeometric.pad_keypoints(points, 7, 0, 0, 0, _REFLECT, (8, 8), visible_window=(0, 1, 8, 15))
    np.testing.assert_array_equal(cropped[:, [1, 5]], [[14, 11], [14, 22]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reflect101_padding_ownership(dtype: type[np.floating]) -> None:
    tag = 2**42 + 1 if dtype == np.float64 else 11
    data = np.array([[4, 7, 3, 0.25, 1.5, tag], [4, 7, 8, -0.5, 2, 22], [4, 8, 6, 1, 3, 33]], dtype)
    rows = np.empty((3, 12), dtype)[:, ::2]
    rows[:] = data
    rows.flags.writeable = False
    expected = data[[0, 1, 0, 1, 0, 1, 2]]
    expected[:, 1] = [0, 0, 0, 0, 14, 14, 15]
    expected[2:4, 3] *= -1
    pad = _edge_pad("pad")
    direct = fgeometric.pad_keypoints(rows, 7, 0, 0, 0, _REFLECT, (8, 8))
    leaf = pad(image=_ramp()[..., None], keypoints=rows)["keypoints"]
    for result in (direct, leaf):
        assert result.dtype == dtype
        assert not np.shares_memory(result, rows)
        np.testing.assert_array_equal(result, expected)
    alone = fgeometric.pad_keypoints(rows[:1], 7, 0, 0, 0, _REFLECT, (8, 8))
    np.testing.assert_array_equal(alone, direct[[0, 2, 4]])
    for top in (0, 7):
        empty = fgeometric.pad_keypoints(rows[:0], top, 0, 0, 0, _REFLECT, (8, 8))
        assert empty.shape == (0, 6) and empty.dtype == dtype
    original = fgeometric.pad_keypoints(rows, 0, 0, 0, 0, _REFLECT, (8, 8))
    assert not np.shares_memory(original, rows)
    np.testing.assert_array_equal(original, data)
    np.testing.assert_array_equal(rows, data)


@pytest.mark.parametrize("remove", [False, True])
def test_reflect101_padding_delegating_pad(remove: bool) -> None:
    class CopyPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            return super().apply_to_keypoints(keypoints.copy(), **params)

    for pad in (A.Pad, CopyPad):
        pipeline = A.Compose(
            [pad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1)],
            keypoint_params=A.KeypointParams("xy", remove_invisible=remove),
        )
        points = np.array([[4, 7]], np.float32)
        result = pipeline(image=_ramp(), keypoints=points)["keypoints"]
        np.testing.assert_array_equal(result, [[4, 0], [4, 0], [4, 14]])
        assert not np.shares_memory(result, points)
        np.testing.assert_array_equal(points, [[4, 7]])
        empty = pipeline(image=_ramp(), keypoints=points[:0])["keypoints"]
        assert empty.shape == (0, 2) and empty.dtype == points.dtype
    with pytest.raises(ValueError, match="min_height"):
        A.PadIfNeeded(min_height=15, pad_height_divisor=2)


def _json_record(result: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"])))


@pytest.mark.parametrize("route", _DIRECT_PADS)
@pytest.mark.parametrize("targets", ["labeled", "both", "alias"])
@pytest.mark.parametrize("remove", [False, True])
def test_reflect101_padding_replay(route: str, targets: str, remove: bool) -> None:
    pipeline = A.ReplayCompose(
        [_edge_pad(route)],
        seed=137,
        keypoint_params=A.KeypointParams(
            "xy", remove_invisible=remove, label_fields=["ids"] if targets == "labeled" else None
        ),
        additional_targets={"spare": "keypoints"} if targets != "labeled" else {},
    )
    data: dict[str, Any] = {"image": _ramp(), "mask": (_ramp() % 5 == 1).astype(np.uint8)}
    points = np.array([[4, 6.9], [4, 7]], np.float32)
    if targets != "alias":
        data["keypoints"] = points.copy()
    if targets == "labeled":
        data["ids"] = [11, 22]
    else:
        data["spare"] = points[::-1].copy()
    recorded = pipeline(**deepcopy(data))
    fresh = deepcopy(data)
    replayed = A.ReplayCompose.replay(_json_record(recorded), **fresh)
    for key in ("image", "mask"):
        expected = np.pad(data[key], ((7, 0), (0, 0)), mode="reflect")
        for result in (recorded, replayed):
            np.testing.assert_array_equal(result[key], expected)
    expected_rows = np.array([[4, y] for y in [-0.1, 0, 0.1, 0, 13.9, 14]])
    for key in ("keypoints", "spare"):
        if key in data:
            reference = A.Compose([_edge_pad(route)], keypoint_params=A.KeypointParams("xy", remove_invisible=remove))
            standalone = reference(image=_ramp(), keypoints=data[key].copy())["keypoints"]
            for result in (recorded, replayed):
                _assert_points(result[key], expected_rows if key == "keypoints" else expected_rows[[1, 0, 3, 2, 5, 4]])
                np.testing.assert_array_equal(result[key], standalone)
    if targets == "labeled":
        for result in (recorded, replayed):
            np.testing.assert_array_equal(result["ids"], [11, 22] * 3)
    for key, value in data.items():
        replayed[key][0] = 0
        np.testing.assert_array_equal(fresh[key], value)


def test_reflect101_padding_partial_binding() -> None:
    points = np.array([[4, 7]], np.float32)
    mask = np.zeros((8, 8), np.uint8)
    mask[5:, 3:6] = 1
    for bound in (True, False):
        pipeline = A.Compose(
            [_edge_pad("pad")],
            bbox_params=None if bound else A.BboxParams("pascal_voc"),
            keypoint_params=A.KeypointParams("xy", label_fields=["ids"]),
            instance_binding=["masks", "keypoints" if bound else "bboxes"],
        )
        if bound:
            instance = {"mask": mask.copy(), "keypoints": points.copy(), "keypoint_labels": {"ids": [22]}}
            (survivor,) = pipeline(image=_ramp(), instances=[instance])["instances"]
            actual, labels = survivor["keypoints"], survivor["keypoint_labels"]["ids"]
            np.testing.assert_array_equal(survivor["mask"], np.pad(mask, ((7, 0), (0, 0)), mode="reflect"))
        else:
            result = pipeline(
                image=_ramp(),
                instances=[{"bbox": np.array([3, 5, 6, 8], np.float32), "mask": mask.copy()}],
                keypoints=points.copy(),
                ids=[22],
            )
            assert len(result["instances"]) == 2
            actual, labels = result["keypoints"], result["ids"]
        np.testing.assert_array_equal(actual, [[4, 0], [4, 0], [4, 14]])
        np.testing.assert_array_equal(labels, [22, 22, 22])

    internal = np.array([[4, 7, 0, 0, 1, 0]], np.float32)
    paired = fgeometric.pad_keypoints(internal, 7, 0, 0, 0, _REFLECT, (8, 8), copy_id_stride=1)
    np.testing.assert_array_equal(paired[:, :2], [[4, 0], [4, 14]])
    assert paired[0, -1] < 0 and paired[1, -1] == 0


def _bound_pipeline(
    leaf: A.DualTransform, *, masks: bool = False, aliases: bool = True, replay: bool = False
) -> A.Compose:
    compose = A.ReplayCompose if replay else A.Compose
    return compose(
        [leaf],
        seed=137,
        keypoint_params=A.KeypointParams("xy", remove_invisible=False, label_fields=["point"]),
        bbox_params=A.BboxParams("pascal_voc", label_fields=["label"]),
        additional_targets={"spare": "keypoints"} if aliases else {},
        instance_binding=["bboxes", "keypoints", "masks"] if masks else ["bboxes", "keypoints"],
    )


def _bound_data(route: str = "pad", *, masks: bool = False, label: int = 11, spare: float | None = 7) -> dict[str, Any]:
    bottom = route == "before_crop"
    y = 0 if bottom else 7
    image = _ramp(9 if route == "exclude" else 8)
    instance = {
        "bbox": np.array([3, 0, 6, 3] if bottom else [3, 5, 6, 8], np.float32),
        "bbox_labels": {"label": label},
        "keypoints": np.array([[4, y]], np.float32),
        "keypoint_labels": {"point": [label + 11]},
    }
    if masks:
        mask = np.zeros_like(image)
        mask[0 if bottom else 5 : 3 if bottom else 8, 3:6] = 1
        instance["mask"] = mask
    data = {"image": image}
    if spare is not None:
        data["spare"] = np.array([[4, spare]], np.float32)
    return {**data, "instances": [instance]}


def _assert_instances(result: dict[str, Any], reference: dict[str, Any], *, count: int = 2) -> None:
    np.testing.assert_array_equal(result["image"], reference["image"])
    assert len(result["instances"]) == len(reference["instances"]) == count
    for actual, expected in zip(result["instances"], reference["instances"], strict=True):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, dict):
                assert actual[key].keys() == value.keys()
                for field, label in value.items():
                    np.testing.assert_array_equal(actual[key][field], label)
            else:
                np.testing.assert_array_equal(actual[key], value)


@pytest.mark.parametrize("masks", [False, True])
def test_reflect101_padding_bound_controls(masks: bool) -> None:
    result = _bound_pipeline(_edge_pad("pad"), masks=masks, aliases=False)(**_bound_data(masks=masks, spare=None))
    boxes = A.Compose([_edge_pad("pad")], bbox_params=A.BboxParams("pascal_voc"))(
        image=_ramp(), bboxes=np.array([[3, 5, 6, 8]], np.float32)
    )["bboxes"]
    instances = sorted(result["instances"], key=lambda item: item["bbox"][1])
    assert len(instances) == len(boxes) == 2
    _assert_points(np.stack([item["bbox"] for item in instances]), boxes)
    _assert_points(boxes, [[3, 0, 6, 3], [3, 12, 6, 15]])
    for instance, y, top in zip(instances, [0, 14], [0, 12], strict=True):
        np.testing.assert_array_equal(instance["keypoints"], [[4, y]])
        assert instance["bbox_labels"]["label"] == 11
        np.testing.assert_array_equal(instance["keypoint_labels"]["point"], [22])
        if masks:
            expected = np.zeros((15, 8), np.uint8)
            expected[top : top + 3, 3:6] = 1
            np.testing.assert_array_equal(instance["mask"], expected)


@pytest.mark.parametrize("masks", [False, True])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    ("route", "spare", "ys"),
    [
        *[(route, 7, [0, 0, 14]) for route in _DIRECT_PADS],
        *[(route, 6.9, [-0.1, 0.1, 13.9]) for route in _DIRECT_PADS],
        ("before_crop", 0, [-1, 13, 13]),
        ("exclude", 8, [16]),
    ],
)
def test_reflect101_padding_bound_and_free_alias(
    route: str, spare: float, ys: list[float], masks: bool, replay: bool
) -> None:
    pipeline = _bound_pipeline(_edge_pad(route), masks=masks, replay=replay)
    bound = _bound_pipeline(_edge_pad(route), masks=masks, aliases=False)(**_bound_data(route, masks=masks, spare=None))
    free = A.Compose([_edge_pad(route)], keypoint_params=A.KeypointParams("xy", remove_invisible=False))
    data = _bound_data(route, masks=masks, spare=spare)
    expected = free(image=data["image"].copy(), keypoints=data["spare"].copy())["keypoints"]
    recorded = pipeline(**deepcopy(data))
    results = [recorded]
    if replay:
        results.append(A.ReplayCompose.replay(_json_record(recorded), **deepcopy(data)))
    for result in results:
        # After cropping to height 8, padding 8 brings a third raster box into the window.
        _assert_instances(result, bound, count=3 if route == "exclude" else 2)
        if route in _DIRECT_PADS:
            instances = sorted(result["instances"], key=lambda item: item["bbox"][1])
            for instance, y in zip(instances, [0, 14], strict=True):
                np.testing.assert_array_equal(instance["keypoints"], [[4, y]])
                assert instance["bbox_labels"]["label"] == 11
                np.testing.assert_array_equal(instance["keypoint_labels"]["point"], [22])
        assert "point" not in result and "label" not in result
        _assert_points(result["spare"], [[4, y] for y in ys])
        np.testing.assert_array_equal(result["spare"], expected)


@pytest.mark.parametrize("delegating", [False, True])
def test_reflect101_padding_registered_aliases(delegating: bool) -> None:
    class CopyPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            return super().apply_to_keypoints(keypoints.copy(), **params)

    leaf = CopyPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1) if delegating else _edge_pad("pad")
    pipeline = _bound_pipeline(leaf)
    pipeline.add_targets({"spare": "keypoints", "another": "keypoints"})
    with pytest.raises(ValueError, match="spare"):
        pipeline.add_targets({"spare": "image"})
    if not delegating:
        pipeline = pickle.loads(pickle.dumps(pipeline))  # noqa: S301 - locally constructed pipeline
    result = pipeline(**_bound_data(), another=np.array([[5, 6.9]], np.float32))
    _assert_instances(result, _bound_pipeline(_edge_pad("pad"), aliases=False)(**_bound_data(spare=None)))
    np.testing.assert_array_equal(result["spare"], [[4, 0], [4, 0], [4, 14]])
    _assert_points(result["another"], [[5, -0.1], [5, 0.1], [5, 13.9]])


@pytest.mark.parametrize("route", [*_DIRECT_PADS, "before_crop"])
@pytest.mark.parametrize("masks", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_reflect101_padding_canonical_registration(route: str, masks: bool, split: bool) -> None:
    leaf = _edge_pad(route)
    canonical = leaf._key2func["keypoints"]
    if split:
        leaf.add_targets({"spare": "keypoints"})
        leaf.add_targets({"keypoints": "spare"})
    else:
        leaf.add_targets({"spare": "keypoints", "keypoints": "spare"})

    def bound_call(pipeline: A.Compose) -> dict[str, Any]:
        return pipeline(**_bound_data(route, masks=masks, spare=None))

    reference = bound_call(_bound_pipeline(_edge_pad(route), masks=masks, aliases=False))
    pipeline = _bound_pipeline(leaf, masks=masks, aliases=False)
    _assert_instances(bound_call(pipeline), reference)
    assert leaf._key2func["keypoints"] is canonical
    leaf.add_targets({"keypoints": "spare"})
    pipeline.add_targets({"spare": "keypoints"})
    restored = pickle.loads(pickle.dumps(pipeline))  # noqa: S301 - locally constructed pipeline
    result = restored(**_bound_data(route, masks=masks, spare=0 if route == "before_crop" else 7))
    _assert_instances(result, reference)
    ys = [-1, 13, 13] if route == "before_crop" else [0, 0, 14]
    np.testing.assert_array_equal(result["spare"], [[4, y] for y in ys])


@pytest.mark.parametrize(("mode", "ys"), [(cv2.BORDER_REFLECT, [-1, 14]), (cv2.BORDER_WRAP, [6, 14])])
def test_reflect101_padding_mixed_other_modes(mode: int, ys: list[int]) -> None:
    strides = []

    class ObservingPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            strides.append(keypoint_copy_id_stride())
            return super().apply_to_keypoints(keypoints, **params)

    result = _bound_pipeline(ObservingPad(padding=(0, 7, 0, 0), border_mode=mode, p=1))(**_bound_data())
    assert strides == [1, 1]
    _assert_instances(result, _bound_pipeline(_edge_pad("pad", mode), aliases=False)(**_bound_data(spare=None)))
    np.testing.assert_array_equal(result["spare"], [[4, y] for y in ys])


@pytest.mark.parametrize("fail", [False, True])
def test_reflect101_padding_nested_alias_restores_stride(fail: bool) -> None:
    entries = []
    in_alias = False

    class NestedPad(A.Pad):
        def apply_to_bboxes(self, *args: Any, **params: Any) -> np.ndarray:
            if fail:
                raise RuntimeError("inner")
            return super().apply_to_bboxes(*args, **params)

    class ProbingPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            nonlocal in_alias
            stride = keypoint_copy_id_stride()
            entries.append((keypoints[0, 0], stride))
            if in_alias:
                if fail:
                    raise RuntimeError("alias sentinel")
                return super().apply_to_keypoints(keypoints.copy(), **params)
            boxes = np.array([[0.1, 0.1, 0.4, 0.4, 0], [0.5, 0.5, 0.9, 0.9, 1]], np.float32)
            nested = NestedPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1)
            if fail:
                with pytest.raises(RuntimeError, match="inner"):
                    nested(image=_ramp()[..., None], bboxes=boxes)
            else:
                bound = np.array([[4, 7, 0, 0, 1, 1]], np.float32)
                inner = nested(image=_ramp()[..., None], bboxes=boxes, keypoints=bound)
                # Two inner boxes give a different stride from both the outer instance and its free alias.
                np.testing.assert_array_equal(inner["keypoints"][:, [1, 5]], [[0, -6], [14, 1]])
            assert keypoint_copy_id_stride() == stride
            if keypoints[0, 0] == 4:
                tagged = keypoints.copy()
                tagged[0, 0] = 6
                in_alias = True
                try:
                    if fail:
                        with pytest.raises(RuntimeError, match="alias sentinel"):
                            self._key2func["spare"](tagged, **params)
                    else:
                        self._key2func["spare"](tagged, **params)
                    assert keypoint_copy_id_stride() == 1
                finally:
                    in_alias = False
            return super().apply_to_keypoints(keypoints.copy(), **params)

    data = _bound_data()
    data["spare"][0, 0] = 5
    result = _bound_pipeline(ProbingPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1))(**data)
    _assert_instances(result, _bound_pipeline(_edge_pad("pad"), aliases=False)(**_bound_data(spare=None)))
    assert entries == [(5, 0), (4, 1), (6, 0)]
    np.testing.assert_array_equal(result["spare"], [[5, 0], [5, 0], [5, 14]])


def _uniform_padding_params(route: str) -> dict[str, Any]:
    params = {"shape": (9 if route == "exclude" else 8, 8, 1), "bbox_type": "hbb"}
    if route == "before_crop":
        pads = {"pad_top": 0, "pad_bottom": 7, "pad_left": 0, "pad_right": 0}
        return {**params, "crop_coords": (0, 8, 8, 15), "pad_params": pads}
    if route in {"crop_and_pad", "exclude"}:
        top = 8 if route == "exclude" else 7
        return {
            **params,
            "crop_params": (0, 0, 8, 8) if route == "exclude" else None,
            "pad_params": (top, 0, 0, 0),
            "result_shape": (8 + top, 8),
            "fill": 0,
        }
    return {**params, "pad_top": 7, "pad_bottom": 0, "pad_left": 0, "pad_right": 0}


@pytest.mark.parametrize("empty_boxes", [False, True])
@pytest.mark.parametrize(
    ("route", "source", "ys"),
    [*((name, 7, [0, 0, 14]) for name in (*_DIRECT_PADS, "replay")), ("exclude", 8, [16]), ("before_crop", 7, [-1])],
)
def test_reflect101_padding_nested_free_points(route: str, source: int, ys: list[int], empty_boxes: bool) -> None:
    if route == "replay":
        recorder = A.ReplayCompose([_edge_pad("pad")], seed=137, bbox_params=A.BboxParams("pascal_voc"))
        recorded = recorder(image=_ramp(), bboxes=np.empty((0, 4), np.float32))
        # Re-enter the recorded leaf directly. A public ReplayCompose call would start a new root invocation.
        inner = A.ReplayCompose._restore_for_replay(recorded["replay"]["transforms"][0])
    elif route == "before_crop":
        # The crop discards the mirror at y=7. Keep the original even though it lands one row above the output.
        inner = A.Crop(
            x_min=0, y_min=8, x_max=8, y_max=15, pad_if_needed=True, pad_position="top_left", border_mode=_REFLECT, p=1
        )
    else:
        inner = _edge_pad(route)
    inner.add_targets({"spare": "keypoints"})
    row = np.array([[4, source, 0, 0, 1, 137]], np.float32)
    data = {"image": _ramp(9 if route == "exclude" else 8)[..., None], "keypoints": row, "spare": row.copy()}
    if empty_boxes:
        data["bboxes"] = np.empty((0, 5), np.float32)
    standalone = inner(**deepcopy(data))
    for name in ("keypoints", "spare"):
        np.testing.assert_array_equal(standalone[name][:, [1, 5]], [[y, 137] for y in ys])

    def check_uniform() -> None:
        actual = inner.apply_with_uniform_params(_uniform_padding_params(route), **deepcopy(data))
        for name in ("keypoints", "spare"):
            np.testing.assert_array_equal(actual[name], standalone[name])

    if route != "replay":
        check_uniform()

    class OuterPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            assert keypoint_copy_id_stride() == 1
            actual = inner(**deepcopy(data))
            assert keypoint_copy_id_stride() == 1
            for name in ("keypoints", "spare"):
                np.testing.assert_array_equal(actual[name], standalone[name])
            if route != "replay":
                check_uniform()
                assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == (1, 1)
            return super().apply_to_keypoints(keypoints, **params)

    leaf = OuterPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1)
    pipeline = _bound_pipeline(leaf, masks=True, aliases=False)
    peer = _bound_pipeline(_edge_pad("pad"), masks=True, aliases=False)
    for label in (11, 33):
        outer = _bound_data(masks=True, label=label, spare=None)
        _assert_instances(pipeline(**deepcopy(outer)), peer(**outer))


@pytest.mark.parametrize("uniform", [False, True])
def test_reflect101_padding_nested_failure_restores_binding(uniform: bool) -> None:
    entries = []

    class RaisingPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            entries.append((bbox_copy_id_stride(), keypoint_copy_id_stride()))
            if len(entries) == 2:
                raise RuntimeError("inner free point")
            return super().apply_to_keypoints(keypoints.copy(), **params)

    class OuterPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            inner = RaisingPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1)
            inner.add_targets({"spare": "keypoints"})

            def apply_inner() -> dict[str, Any]:
                row = np.array([[4, 7, 0, 0, 1, 137]], np.float32)
                data = {"image": _ramp()[..., None], "keypoints": row, "spare": row.copy()}
                if uniform:
                    return inner.apply_with_uniform_params(_uniform_padding_params("pad"), **data)
                return inner(**data)

            assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == (1, 1)
            with pytest.raises(RuntimeError, match="inner free point"):
                apply_inner()
            assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == (1, 1)
            result = apply_inner()
            assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == (1, 1)
            assert entries == [(1, 0)] * 4
            for name in ("keypoints", "spare"):
                np.testing.assert_array_equal(result[name][:, [1, 5]], [[0, 137], [0, 137], [14, 137]])
            if uniform:
                # With a real box the canonical handler still needs its bound stride.
                paired = inner.apply_with_uniform_params(
                    _uniform_padding_params("pad"),
                    image=_ramp()[..., None],
                    bboxes=np.array([[0.375, 0.625, 0.75, 1, 0]], np.float32),
                    keypoints=np.array([[4, 7, 0, 0, 1, 0]], np.float32),
                )
                assert entries[-1] == (1, 1)
                np.testing.assert_array_equal(paired["keypoints"][:, [1, 5]], [[0, -3], [14, 0]])
            return super().apply_to_keypoints(keypoints, **params)

    pipeline = _bound_pipeline(OuterPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1), aliases=False)
    peer = _bound_pipeline(_edge_pad("pad"), aliases=False)
    _assert_instances(pipeline(**_bound_data(spare=None)), peer(**_bound_data(spare=None)))


@pytest.mark.parametrize("outer_mode", [_REFLECT, cv2.BORDER_CONSTANT], ids=["active", "idle"])
@pytest.mark.parametrize(
    ("bound", "box_ids", "points"),
    [
        (True, [-3, 0], [[0, -3], [14, 0]]),
        (True, [-5, -6, 0, 1], [[0, -6], [14, 1]]),
        (False, [-3, 0], [[0, 137], [0, 137], [14, 137]]),
    ],
    ids=["bound", "two-inner-boxes", "free"],
)
def test_reflect101_padding_nested_uniform_binding(
    outer_mode: int, bound: bool, box_ids: list[int], points: list[list[int]]
) -> None:
    count = len(box_ids) // 2
    entries = []
    outer = []

    class InnerPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            entries.append((bbox_copy_id_stride(), keypoint_copy_id_stride()))
            if len(entries) == 1:
                raise RuntimeError("inner canonical")
            return super().apply_to_keypoints(keypoints, **params)

    inner = InnerPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1)
    inner.add_targets({"sibling": "keypoints"})

    def dispatch() -> dict[str, Any]:
        return inner.apply_with_uniform_params(
            _uniform_padding_params("pad"),
            image=_ramp()[..., None],
            bboxes=np.array([[0.375, 0.625, 0.75, 1, i] for i in range(count)], np.float32),
            keypoints=np.array([[4, 7, 0, 0, 1, count - 1 if bound else 137]], np.float32),
            sibling=np.array([[6, 7, 0, 0, 1, 138]], np.float32),
        )

    class OuterPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            saved = (bbox_copy_id_stride(), keypoint_copy_id_stride())
            outer.append((keypoints[0, 0], saved))
            entries.clear()
            with pytest.raises(RuntimeError, match="inner canonical"):
                dispatch()
            assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == saved
            result = dispatch()
            assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == saved
            np.testing.assert_array_equal(result["bboxes"][:, -1], box_ids)
            np.testing.assert_array_equal(result["keypoints"][:, [1, 5]], points)
            np.testing.assert_array_equal(result["sibling"][:, [1, 5]], [[0, 138], [0, 138], [14, 138]])
            assert entries == [(count, count if bound else 0)] * 2 + [(count, 0)]
            return super().apply_to_keypoints(keypoints, **params)

    leaf = OuterPad(padding=(0, 7, 0, 0), border_mode=outer_mode, p=1)
    active = int(outer_mode == _REFLECT)
    free_y = [0, 0, 14] if active else [14]
    data = _bound_data(masks=True)
    data["spare"][0, 0] = 5
    if bound:
        result = _bound_pipeline(leaf, masks=True)(**data)
        peer = _bound_pipeline(_edge_pad("pad", outer_mode), masks=True, aliases=False)
        _assert_instances(result, peer(**_bound_data(masks=True, spare=None)), count=1 + active)
    else:
        # The same (1, 0) strides can also mean that the root binds only boxes and masks.
        instance = data["instances"][0]
        data["keypoints"] = instance.pop("keypoints")
        del instance["keypoint_labels"]
        pipeline = A.Compose(
            [leaf],
            seed=137,
            additional_targets={"spare": "keypoints"},
            bbox_params=A.BboxParams("pascal_voc", label_fields=["label"]),
            keypoint_params=A.KeypointParams("xy"),
            instance_binding=["bboxes", "masks"],
        )
        result = pipeline(**data)
        np.testing.assert_array_equal(result["keypoints"], [[4, y] for y in free_y])
    assert sorted(outer) == [(4, (active, active * bound)), (5, (active, 0))]
    np.testing.assert_array_equal(result["spare"], [[5, y] for y in free_y])


def _record_uniform_params(inner: A.DualTransform) -> dict[str, Any]:
    recorder = A.ReplayCompose([deepcopy(inner)], bbox_params=A.BboxParams("pascal_voc"), seed=137)
    record = recorder(image=_ramp(), bboxes=np.empty((0, 4), np.float32))
    return record["replay"]["transforms"][0]["params"]["params"]


@pytest.mark.parametrize("route", [*_DIRECT_PADS, "before_crop"])
@pytest.mark.parametrize("masks", [False, True])
def test_reflect101_padding_nested_uniform_instances(route: str, masks: bool) -> None:
    # An outer transform can delegate preprocessed targets without itself making any border copies.
    inner = (
        A.CropAndPad(px=(7, 0, 0, -1), keep_size=False, border_mode=_REFLECT, p=1)
        if route == "crop_and_pad"
        else _edge_pad(route)
    )
    uniform = _record_uniform_params(inner)
    inner.add_targets({"spare": "keypoints"})
    calls = []

    class Delegate(A.NoOp):
        def apply_with_uniform_params(self, params: Any, *args: Any, **data: Any) -> dict[str, Any]:
            assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == (0, 0)
            expected = inner(**deepcopy(data))
            actual = inner.apply_with_uniform_params(uniform, **data)
            assert (bbox_copy_id_stride(), keypoint_copy_id_stride()) == (0, 0)
            for name in ("bboxes", "keypoints", "spare"):
                np.testing.assert_array_equal(actual[name], expected[name])
            calls.append(len(data["bboxes"]))
            return actual

    data = _bound_data(route, masks=masks, spare=0 if route == "before_crop" else 7)
    data["spare"][0, 0] = 5
    if masks:
        other = _bound_data(route, masks=True, label=33, spare=None)["instances"][0]
        other["bbox"][[0, 2]] -= 2
        other["keypoints"][0, 0] -= 2
        other["mask"] = np.roll(other["mask"], -2, axis=1)
        data["instances"].append(other)
        data["spare"] = np.repeat(data["spare"], 2, axis=0)
    reference = _bound_pipeline(deepcopy(inner), masks=masks)(**deepcopy(data))
    result = _bound_pipeline(Delegate(p=1), masks=masks)(**data)
    count = 2 if masks else 1
    assert calls == [count]
    _assert_instances(result, reference, count=2 * count)
    np.testing.assert_array_equal(result["spare"], reference["spare"])
    assert len(result["spare"]) == 3 * count
    assert all(len(instance["keypoints"]) == 1 for instance in result["instances"])


def test_reflect101_padding_nested_uniform_unbound_payloads() -> None:
    inner = _edge_pad("pad")
    inner.add_targets({"spare": "keypoints"})
    calls = []

    class Delegate(A.NoOp):
        def apply_with_uniform_params(self, params: Any, *args: Any, **data: Any) -> dict[str, Any]:
            result = inner.apply_with_uniform_params(
                _uniform_padding_params("pad"),
                image=data["image"],
                bboxes=np.array([[0.375, 0.625, 0.75, 1, 66]], np.float32),
                keypoints=np.array([[4, 7, 0, 0, 1, 137]], np.float32),
                spare=np.array([[5, 7, 0, 0, 1, 138]], np.float32),
            )
            np.testing.assert_array_equal(result["bboxes"][:, -1], [66, 66])
            for name, tag in (("keypoints", 137), ("spare", 138)):
                np.testing.assert_array_equal(result[name][:, [1, 5]], [[0, tag], [0, tag], [14, tag]])
            calls.append(True)
            return data

    A.Compose([Delegate(p=1)], seed=137)(image=_ramp())
    assert calls == [True]


@pytest.mark.parametrize(
    ("inner", "y"),
    [
        (_edge_pad("needed"), 7),
        (A.CropAndPad(px=(7, 0, 0, -1), keep_size=False, border_mode=_REFLECT, p=1), 7),
        (_edge_pad("before_crop"), 0),
        (_edge_pad("pad", cv2.BORDER_REFLECT), 0),
        (_edge_pad("pad", cv2.BORDER_WRAP), 7),
        (A.Affine(translate_px={"x": (0, 0), "y": (2, 2)}, border_mode=_REFLECT, p=1), 1),
        (A.Rotate(angle_range=(30, 30), border_mode=_REFLECT, p=1), 7),
        (A.SafeRotate(angle_range=(30, 30), border_mode=_REFLECT, p=1), 7),
    ],
    ids=["needed", "crop_first", "pad_first", "reflect", "wrap", "affine", "rotate", "safe_rotate"],
)
def test_reflect101_padding_nested_uniform_consumers(inner: A.DualTransform, y: int) -> None:
    # Get the complete parameters from the real sampler, including the two different rotation matrices.
    uniform = _record_uniform_params(inner)
    top = 5 if y == 7 else 0
    data = {
        "image": _ramp()[..., None],
        "bboxes": np.array([[3 / 8, top / 8, 6 / 8, (top + 3) / 8, 0]], np.float32),
        "keypoints": np.array([[4, y, 0, 0, 1, 0]], np.float32),
    }
    entries = []

    class OuterPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            stride = keypoint_copy_id_stride()
            entries.append((keypoints[0, 0], stride))
            sampled = inner(**deepcopy(data))
            assert keypoint_copy_id_stride() == stride
            actual = inner.apply_with_uniform_params(uniform, **deepcopy(data))
            assert keypoint_copy_id_stride() == stride
            # Uniform dispatch keeps the raw tiles. Every surviving sampled box must own a point.
            parents = set(sampled["bboxes"][:, -1])
            assert min(parents) < 0
            assert parents.issubset(actual["bboxes"][:, -1])
            assert parents.issubset(actual["keypoints"][:, -1])
            np.testing.assert_array_equal(actual["keypoints"], sampled["keypoints"])
            return super().apply_to_keypoints(keypoints, **params)

    outer = _bound_data()
    outer["spare"][0, 0] = 5
    _bound_pipeline(OuterPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1))(**outer)
    assert entries == [(5, 0), (4, 1)]


def test_reflect101_padding_threaded_alias() -> None:
    barrier = Barrier(2, timeout=5)
    inner = _edge_pad("pad")
    inner.add_targets({"spare": "keypoints"})

    class ConcurrentPad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
            barrier.wait()
            stride = keypoint_copy_id_stride()
            row = np.array([[4, 7, 0, 0, 1, 137]], np.float32)
            nested = inner(image=_ramp()[..., None], keypoints=row, spare=row.copy())
            for name in ("keypoints", "spare"):
                np.testing.assert_array_equal(nested[name][:, [1, 5]], [[0, 137], [0, 137], [14, 137]])
            assert keypoint_copy_id_stride() == stride
            return super().apply_to_keypoints(keypoints, **params)

    pipeline = _bound_pipeline(ConcurrentPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1))
    serial = _bound_pipeline(_edge_pad("pad"))
    calls = [_bound_data(label=11), _bound_data(label=33, spare=6.9)]
    references = [serial(**deepcopy(data)) for data in calls]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(pipeline, **data) for data in calls]
        for future, expected in zip(futures, references, strict=True):
            actual = future.result(timeout=5)
            _assert_instances(actual, expected)
            np.testing.assert_array_equal(actual["spare"], expected["spare"])
    np.testing.assert_array_equal(references[0]["spare"], [[4, 0], [4, 0], [4, 14]])


@pytest.mark.parametrize("strict", [False, True])
def test_reflect101_padding_reject_retry_and_replay(strict: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    def make() -> A.ReplayCompose:
        return A.ReplayCompose(
            [A.PadIfNeeded(min_height=15, min_width=13, position="random", border_mode=_REFLECT, p=1)],
            keypoint_params=A.KeypointParams("xy", remove_invisible=True, label_fields=["ids"]),
            strict=strict,
            seed=137,
            p=1,
        )

    def data(y: int = 7) -> dict[str, Any]:
        return {"image": _ramp(), "keypoints": np.array([[4, y]], np.float32), "ids": [11]}

    def compare(actual: dict[str, Any], expected: dict[str, Any]) -> None:
        for key in ("image", "keypoints", "ids"):
            np.testing.assert_array_equal(actual[key], expected[key])

    def no_sample(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Replay resampled the padding")

    pipeline, peer = make(), make()
    oracle = random.Random(137)
    initial = pipeline.py_random.getstate()
    numpy_state = deepcopy(pipeline.random_generator.bit_generator.state)
    with pytest.raises(ValueError, match="Expected y for keypoint"):
        pipeline(**data(8))
    assert pipeline.py_random.getstate() == initial
    assert pipeline.random_generator.bit_generator.state == numpy_state
    for step in range(2):
        result, expected = pipeline(**data()), peer(**data())
        compare(result, expected)
        top, left = oracle.randint(0, 7), oracle.randint(0, 5)
        for call in (result, expected):
            params = call["replay"]["transforms"][0]["params"]["params"]
            assert tuple(params[key] for key in ("pad_top", "pad_bottom", "pad_left", "pad_right")) == (
                top,
                7 - top,
                left,
                5 - left,
            )
        np.testing.assert_array_equal(
            result["image"], np.pad(_ramp(), ((top, 7 - top), (left, 5 - left)), mode="reflect")
        )
        assert pipeline.py_random.getstate() == peer.py_random.getstate() == oracle.getstate() != initial
        assert pipeline.random_generator.bit_generator.state == peer.random_generator.bit_generator.state == numpy_state
        if step == 0:
            with monkeypatch.context() as guard:
                guard.setattr(A.PadIfNeeded, "sample_parameters", no_sample)
                compare(A.ReplayCompose.replay(_json_record(result), **data()), result)
            assert pipeline.py_random.getstate() == oracle.getstate()
            assert pipeline.random_generator.bit_generator.state == numpy_state


@pytest.mark.parametrize(
    ("route", "mode", "ys"),
    [
        *[(route, _REFLECT, [3, 11]) for route in _DIRECT_PADS],
        ("before_crop", _REFLECT, [3, 9]),
        ("pad", cv2.BORDER_REFLECT, [2, 11]),
        ("pad", cv2.BORDER_WRAP, [3, 11]),
        ("native", _REFLECT, [4]),
        ("native", cv2.BORDER_REFLECT, [4]),
    ],
)
def test_reflect101_padding_alias_tensor_dispatch(
    route: str, mode: int, ys: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    conversions = 0
    convert = transforms_interface.tensor_to_numpy_storage

    def counting_convert(value: torch.Tensor) -> np.ndarray:
        nonlocal conversions
        conversions += 1
        return convert(value)

    class NativePad(A.Pad):
        def apply_to_keypoints(self, keypoints: np.ndarray | torch.Tensor, **params: Any) -> np.ndarray | torch.Tensor:
            seen.append(type(keypoints))
            if isinstance(keypoints, torch.Tensor):
                return keypoints.clone()
            return super().apply_to_keypoints(keypoints, **params)

    def make() -> A.DualTransform:
        leaf = NativePad(padding=(0, 7, 0, 0), border_mode=mode, p=1) if route == "native" else _edge_pad(route, mode)
        leaf.add_targets({"spare": "keypoints"})
        return leaf

    def call(leaf: A.DualTransform, key: str) -> torch.Tensor:
        before = conversions
        seen.clear()
        image = _ramp()[..., None]
        points = torch.tensor([[4, 4, 0, 0, 1, 137]], dtype=torch.float32)
        original = points.clone()
        result = leaf(image=image, **{key: points})[key]
        assert conversions - before == int(route != "native")
        assert seen == ([torch.Tensor] if route == "native" else [])
        assert isinstance(result, torch.Tensor) and result.device.type == "cpu" and result.dtype == torch.float32
        assert result.data_ptr() != points.data_ptr()
        assert torch.equal(points, original)
        np.testing.assert_array_equal(image, _ramp()[..., None])
        assert result[:, [0, 1, 5]].tolist() == [[4, y, 137] for y in ys]
        if route == "native":
            assert torch.equal(result, original)
        return result

    def fresh() -> weakref.ReferenceType:
        leaf = make()
        assert torch.equal(call(leaf, "spare"), canonical)
        return weakref.ref(leaf)

    monkeypatch.setattr(transforms_interface, "tensor_to_numpy_storage", counting_convert)
    cache_info = transforms_interface._handler_accepts_tensor.cache_info
    warm = make()
    canonical = call(warm, "keypoints")
    before = cache_info()
    assert torch.equal(call(warm, "spare"), canonical)
    first = cache_info()
    refs = [fresh() for _ in range(16)]
    after = cache_info()
    assert first.hits >= before.hits + 1 and after.hits >= first.hits + 16
    assert before.misses == first.misses == after.misses
    assert before.currsize == first.currsize == after.currsize
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("route", [*_DIRECT_PADS, "before_crop"])
def test_reflect101_padding_alias_required_parameters(route: str, monkeypatch: pytest.MonkeyPatch) -> None:
    names = {
        "before_crop": {"crop_coords", "pad_params", "shape"},
        "crop_and_pad": {"crop_params", "pad_params", "result_shape", "shape"},
    }.get(route, {"pad_top", "pad_bottom", "pad_left", "pad_right", "shape"})

    def check(leaf: A.DualTransform) -> None:
        canonical, alias = leaf._key2func["keypoints"], leaf._key2func["spare"]
        assert inspect.signature(alias) == inspect.signature(canonical)
        assert required_parameter_names(alias) == required_parameter_names(canonical) == names

    leaf = _edge_pad(route)
    for _ in range(2):
        leaf.add_targets({"spare": "keypoints"})
        check(leaf)
    check(pickle.loads(pickle.dumps(leaf)))  # noqa: S301 - locally constructed transform
    if route == "pad":

        class CustomPad(A.Pad):
            def apply_to_keypoints(
                self,
                keypoints: np.ndarray,
                pad_top: int,
                pad_bottom: int,
                pad_left: int,
                pad_right: int,
                shape: tuple[int, int],
                *,
                extra: bool = False,
                **params: Any,
            ) -> np.ndarray:
                return super().apply_to_keypoints(keypoints, pad_top, pad_bottom, pad_left, pad_right, shape, **params)

        custom = CustomPad(padding=(0, 7, 0, 0), border_mode=_REFLECT, p=1)
        custom.add_targets({"spare": "keypoints"})
        check(custom)

    if route != "crop_and_pad":
        return

    def inputs() -> dict[str, Any]:
        return {"image": _ramp(), "spare": np.array([[4, 4]], np.float32)}

    def unexpected_apply(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Applied an incomplete replay")

    pipeline = A.ReplayCompose(
        [_edge_pad(route)],
        keypoint_params=A.KeypointParams("xy"),
        additional_targets={"spare": "keypoints"},
        seed=137,
        p=1,
    )
    recorded = pipeline(**inputs())
    record = _json_record(recorded)
    replayed = A.ReplayCompose.replay(record, **inputs())
    incomplete = deepcopy(record)
    del incomplete["transforms"][0]["params"]["params"]["result_shape"]
    with monkeypatch.context() as guard:
        guard.setattr(A.CropAndPad, "_apply_with_params", unexpected_apply)
        with pytest.raises(SampledParamsError) as error:
            A.ReplayCompose.replay(incomplete, **inputs())
        assert str(error.value) == "CropAndPad sampled parameters are missing ['result_shape'] for target 'spare'"
    for result in (recorded, replayed, A.ReplayCompose.replay(record, **inputs())):
        np.testing.assert_array_equal(result["image"], np.pad(_ramp(), ((7, 0), (0, 0)), mode="reflect"))
        np.testing.assert_array_equal(result["spare"], [[4, 3], [4, 11]])
