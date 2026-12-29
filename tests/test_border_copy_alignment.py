"""Boxes and keypoints of border copies must land on the pixels that the border mode copies."""

import contextlib
import json
from collections import Counter
from typing import Any

import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.core.keypoints_utils import convert_keypoints_to_albumentations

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
