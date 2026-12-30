import json
from copy import deepcopy
from itertools import pairwise
from typing import Any

import cv2
import numpy as np
import pytest
import torch

import albumentations as A
from albumentations.augmentations.geometric import _functional_images
from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.core.transform_params import SampledParams, SampledParamsError
from tests.helpers import obb_corners_equivalent
from tests.helpers.contract_assertions import assert_contract_values_equal


def _rows(values):
    return np.array(values, dtype=np.float32)


def _replay_with_params(pipeline, data, params):
    record = A.to_dict(pipeline)["transform"]
    record.update(applied=True, params=None)
    record["transforms"][0].update(applied=True, params=SampledParams(params).to_dict())
    return A.ReplayCompose.replay(record, **data)


def _assert_labeled_obb(result, expected_corners):
    cx, cy, width, height, angle, metadata = result["bboxes"][0]
    actual = cv2.boxPoints(((cx, cy), (width, height), angle))
    assert obb_corners_equivalent(actual, expected_corners, atol=1e-4)
    assert result["labels"] == [137]
    assert metadata == 23


@pytest.mark.parametrize(
    ("transform", "resized_shape", "output_shape", "offset"),
    [
        pytest.param(A.LongestMaxSize(max_size=4), (3, 4), (3, 4), (0, 0), id="longest"),
        pytest.param(A.SmallestMaxSize(max_size=3), (3, 5), (3, 5), (0, 0), id="smallest"),
        pytest.param(A.LetterBox(size=(5, 4), p=1), (3, 4), (5, 4), (0, 1), id="letterbox-with-padding"),
    ],
)
def test_rounded_resize_obb_contains_transformed_corners(transform, resized_shape, output_shape, offset):
    height, width = 7, 11
    image = np.arange(height * width, dtype=np.uint8).reshape(height, width)
    bbox = (5.5, 3.5, 4.0, 1.5, 45.0)
    pipeline = A.Compose(
        [transform],
        bbox_params=A.BboxParams(coord_format="cxcywh", bbox_type="obb", label_fields=["labels"]),
    )

    result = pipeline(image=image, bboxes=_rows([bbox]), labels=[137])

    assert result["image"].shape == output_shape
    assert result["labels"] == [137]
    resized_height, resized_width = resized_shape
    source_corners = cv2.boxPoints((bbox[:2], bbox[2:4], bbox[4]))
    expected_corners = source_corners * (resized_width / width, resized_height / height) + offset
    center_x, center_y, box_width, box_height, angle = result["bboxes"][0]
    actual_corners = cv2.boxPoints(((center_x, center_y), (box_width, box_height), angle))
    for x, y in expected_corners:
        assert cv2.pointPolygonTest(actual_corners, (x, y), measureDist=True) >= -1e-5


@pytest.mark.parametrize(
    ("transform", "expected"),
    [
        pytest.param(A.CropAndPad(px=(0, 0, 0, -2), p=1), (0.1, 0.25, 0.7, 0.75), id="crop-and-pad"),
        pytest.param(A.RandomSizedCrop((8, 8), (4, 6), w2h_ratio=1.5, p=1), (0.25, 0.25, 0.75, 0.75), id="sized"),
        pytest.param(
            A.RandomResizedCrop((4, 6), scale=(1, 1), ratio=(1.5, 1.5), p=1),
            (0.25, 0.25, 0.75, 0.75),
            id="resized",
        ),
        pytest.param(A.LetterBox((8, 16), p=1), (5 / 16, 0.25, 11 / 16, 0.75), id="letterbox"),
    ],
)
def test_direct_crop_and_resize_keep_normalized_hbb_support(transform, expected):
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    bboxes = np.array([[0.25, 0.25, 0.75, 0.75, 137]], dtype=np.float32)

    result = transform(image=image, bboxes=bboxes)

    np.testing.assert_allclose(result["bboxes"], [[*expected, 137]], atol=1e-6, rtol=0)


def test_direct_flip_maps_normalized_hbb_alias():
    transform = A.HorizontalFlip(p=1)
    transform.add_targets({"boxes": "bboxes"})
    boxes = np.array([[0.125, 0.25, 0.5, 0.75, 137]], dtype=np.float32)

    result = transform(image=np.zeros((8, 12, 3), dtype=np.uint8), boxes=boxes)

    np.testing.assert_array_equal(result["boxes"], [[0.5, 0.25, 0.875, 0.75, 137]])


def test_legacy_crop_and_pad_replays_normalized_hbb_without_bbox_params():
    transform = A.ReplayCompose([A.CropAndPad(px=(0, 0, 0, -2), p=1)])
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    boxes = np.array([[0.25, 0.25, 0.75, 0.75, 137]], dtype=np.float32)
    result = transform(image=image, bboxes=boxes)
    replay = result["replay"]
    del replay["transforms"][0]["params"]["params"]["bbox_type"]

    replayed = A.ReplayCompose.replay(replay, image=image, bboxes=boxes)

    np.testing.assert_array_equal(replayed["bboxes"], result["bboxes"])


@pytest.mark.parametrize(
    ("transform", "input_shape", "output_shape"),
    [
        pytest.param(A.CropAndPad(px=(-4, -27, 8, 3), keep_size=True, p=1), (60, 100), (60, 100), id="crop-and-pad"),
        pytest.param(A.RandomSizedCrop(min_max_height=(36, 36), size=(36, 76), p=1), (48, 54), (36, 76), id="sized"),
        pytest.param(
            A.RandomResizedCrop(size=(36, 76), scale=(1, 1), ratio=(1, 1), p=1),
            (36, 36),
            (36, 76),
            id="resized",
        ),
        pytest.param(A.RandomSizedBBoxSafeCrop(36, 76, p=1), (48, 54), (36, 76), id="bbox-safe-sized"),
    ],
)
def test_crop_resize_refits_obb_in_output_pixels(transform, input_shape, output_shape):
    height, width = input_shape
    image = np.arange(height * width, dtype=np.uint8).reshape(input_shape)
    bbox = (width / 2, height / 2, 12.0, 6.0, 45.0)
    pipeline = A.ReplayCompose(
        [transform],
        bbox_params=A.BboxParams(coord_format="cxcywh", bbox_type="obb", label_fields=["labels"]),
        seed=137,
    )

    result = pipeline(image=image, bboxes=_rows([[*bbox, 23]]), labels=[137])

    assert result["image"].shape == output_shape
    recorded = result["replay"]["transforms"][0]["params"]["params"]
    if isinstance(transform, A.CropAndPad):
        offset = (3, -4)
        intermediate_height, intermediate_width = 64, 76
    else:
        x_min, y_min, x_max, y_max = recorded["crop_coords"]
        offset = (-x_min, -y_min)
        intermediate_height, intermediate_width = y_max - y_min, x_max - x_min
    output_height, output_width = output_shape
    scales = (output_width / intermediate_width, output_height / intermediate_height)
    assert scales[0] != scales[1]
    corners = cv2.boxPoints((bbox[:2], bbox[2:4], bbox[4]))
    expected = cv2.boxPoints(cv2.minAreaRect(((corners + offset) * scales).astype(np.float32)))
    _assert_labeled_obb(result, expected)


@pytest.mark.parametrize("keep_size", [False, True])
@pytest.mark.parametrize("fit_output", [False, True])
def test_perspective_refits_obb_in_pixels_on_rectangular_frame(keep_size, fit_output):
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    bbox = (40.0, 30.0, 14.0, 6.0, 32.0)
    pipeline = A.ReplayCompose(
        [A.Perspective(scale=(0.12, 0.12), keep_size=keep_size, fit_output=fit_output, p=1)],
        bbox_params=A.BboxParams(coord_format="cxcywh", bbox_type="obb", label_fields=["labels"]),
        seed=137,
    )

    result = pipeline(image=image, bboxes=_rows([[*bbox, 23]]), labels=[137])

    recorded = result["replay"]["transforms"][0]["params"]["params"]
    height, width = result["image"].shape[:2]
    assert (height, width) == (image.shape[:2] if keep_size else (recorded["max_height"], recorded["max_width"]))
    corners = cv2.boxPoints((bbox[:2], bbox[2:4], bbox[4]))
    mapped = cv2.perspectiveTransform(corners[:, None, :], recorded["matrix"])[:, 0, :]
    mapped *= (width / recorded["max_width"], height / recorded["max_height"])
    expected = cv2.boxPoints(cv2.minAreaRect(mapped))
    _assert_labeled_obb(result, expected)


@pytest.mark.parametrize(
    "recorded_shape",
    [None, (60, 100, 3), (54, 84, 3)],
    ids=["sampled", "legacy-replay", "legacy-replay-new-shape"],
)
def test_perspective_keep_size_shares_output_matrix(mocker, recorded_shape):
    image = np.arange(60 * 100 * 3, dtype=np.uint8).reshape(60, 100, 3)
    data = {
        "image": image,
        "images": np.stack((image, image)),
        "mask": image[..., 0].copy(),
        "bboxes": _rows([(20, 10, 42, 27)]),
        "keypoints": _rows([(20, 10)]),
    }
    pipeline = A.ReplayCompose(
        [A.Perspective(scale=(0.12, 0.12), keep_size=True, interpolation=cv2.INTER_NEAREST, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        seed=137,
    )
    warp = mocker.spy(_functional_images, "warp_perspective")
    project = mocker.spy(cv2, "perspectiveTransform")
    if recorded_shape is not None:
        matrix = np.array([[1.08, 0.1, 1.5], [0.03, 1.12, 0.9], [0.001, -0.001, 1]])
        recorded = {
            "matrix": matrix,
            "matrix_bbox": matrix.copy(),
            "max_height": 54,
            "max_width": 84,
            "shape": recorded_shape,
            "bbox_type": "hbb",
        }
        sample = mocker.spy(A.Perspective, "sample_parameters")
        result = _replay_with_params(pipeline, data, recorded)
        sample.assert_not_called()
    else:
        result = pipeline(**data)
        recorded = result["replay"]["transforms"][0]["params"]["params"]

    assert result["image"].shape == image.shape
    np.testing.assert_array_equal(result["images"], np.stack((result["image"], result["image"])))
    matrices = [call.args[1] for call in (*warp.call_args_list, *project.call_args_list)]
    assert len(matrices) == 6
    expected = np.diag([100 / recorded["max_width"], 60 / recorded["max_height"], 1]) @ recorded["matrix"]
    np.testing.assert_array_equal(matrices[0], expected)
    assert all(matrix is matrices[0] for matrix in matrices)


@pytest.mark.parametrize(
    ("transform", "output_shape"),
    [
        pytest.param(A.RandomScale(scale_range=(-0.5, -0.5), p=1), (4, 6), id="random-scale"),
        pytest.param(A.LongestMaxSize(max_size=4), (3, 5), id="longest"),
    ],
)
@pytest.mark.parametrize("legacy_record", [False, True], ids=["current-record", "scale-only-record"])
def test_resize_replay_maps_keypoints_to_current_frame(transform, output_shape, legacy_record):
    pipeline = A.ReplayCompose([transform], keypoint_params=A.KeypointParams(coord_format="xy"))
    keypoints = _rows([(4.0, 2.0)])
    replay = pipeline(image=np.zeros((7, 11), dtype=np.uint8), keypoints=keypoints)["replay"]
    if legacy_record:
        replay["transforms"][0]["params"]["params"].pop("output_shape")
    image = np.zeros((9, 13), dtype=np.uint8)

    result = A.ReplayCompose.replay(replay, image=image, keypoints=keypoints)

    assert result["image"].shape == output_shape
    input_height, input_width = image.shape
    output_height, output_width = output_shape
    x, y = keypoints[0]
    expected = [[(x + 0.5) * output_width / input_width - 0.5, (y + 0.5) * output_height / input_height - 0.5]]
    np.testing.assert_allclose(result["keypoints"], expected, atol=1e-6)


@pytest.mark.parametrize(
    ("transform", "pad_top", "pad_bottom"),
    [
        pytest.param(A.Resize(9, 24, interpolation=cv2.INTER_NEAREST), 0, 0, id="resize"),
        pytest.param(
            A.LetterBox((28, 24), interpolation=cv2.INTER_NEAREST, fill=11, fill_mask=5),
            9,
            10,
            id="letterbox",
        ),
    ],
)
def test_fixed_resize_replay_preserves_output_geometry_and_maps_current_annotations(transform, pad_top, pad_bottom):
    pipeline = A.ReplayCompose(
        [transform],
        bbox_params=A.BboxParams(coord_format="cxcywh", bbox_type="obb", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xyas"),
    )
    recorded = pipeline(
        image=np.zeros((12, 32), dtype=np.uint8),
        bboxes=_rows([(16, 6, 5, 3, 24)]),
        labels=[137],
        keypoints=_rows([(16, 6, 17, 2)]),
    )["replay"]
    image = np.arange(24 * 18, dtype=np.uint8).reshape(24, 18)
    mask = image % 4
    bbox = (9.0, 12.0, 6.0, 4.0, 37.0)
    x, y, angle, scale = (9.25, 12.5, 17, 2)

    result = A.ReplayCompose.replay(
        recorded,
        image=image,
        mask=mask,
        bboxes=_rows([[*bbox, 23]]),
        labels=[137],
        keypoints=_rows([(x, y, angle, scale)]),
    )

    expected_image = cv2.resize(image, (24, 9), interpolation=cv2.INTER_NEAREST)
    expected_mask = cv2.resize(mask, (24, 9), interpolation=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(
        result["image"], np.pad(expected_image, ((pad_top, pad_bottom), (0, 0)), constant_values=11)
    )
    np.testing.assert_array_equal(
        result["mask"], np.pad(expected_mask, ((pad_top, pad_bottom), (0, 0)), constant_values=5)
    )

    scale_x, scale_y = 24 / 18, 9 / 24
    expected_keypoints = [[(x + 0.5) * scale_x - 0.5, (y + 0.5) * scale_y - 0.5 + pad_top, angle, scale * scale_x]]
    np.testing.assert_allclose(result["keypoints"], expected_keypoints, atol=1e-5)

    corners = cv2.boxPoints((bbox[:2], bbox[2:4], bbox[4]))
    mapped = corners * (scale_x, scale_y) + (0, pad_top)
    _assert_labeled_obb(result, cv2.boxPoints(cv2.minAreaRect(mapped.astype(np.float32))))


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(A.NoOp(p=1), id="noop"),
        pytest.param(A.GridDistortion(distort_range=(0, 0), p=1), id="grid"),
        pytest.param(A.OpticalDistortion(distort_range=(0, 0), p=1), id="optical"),
        pytest.param(A.PiecewiseAffine(scale_range=(0, 0), p=1), id="piecewise"),
        pytest.param(A.ThinPlateSpline(scale_range=(0, 0), p=1), id="spline"),
    ],
)
def test_remap_hbb_identity(transform: A.BasicTransform) -> None:
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    boxes = _rows([[0, 0, 8, 8], [7, 7, 8, 8], [2, 2, 3, 3]])
    pipeline = A.Compose([transform], bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["ids"]), seed=1)

    result = pipeline(image=image.copy(), bboxes=boxes.copy(), ids=[10, 11, 12])

    np.testing.assert_array_equal(result["image"], image, strict=True)
    np.testing.assert_array_equal(result["bboxes"], boxes, strict=True)
    assert result["ids"] == [10, 11, 12]


@pytest.mark.parametrize(
    ("size", "box", "distortion"),
    [(32, (11, 11, 16, 16), -0.05), (32, (11, 11, 16, 16), 0.05), (136, (8, 66, 13, 71), 0.05)],
)
def test_remap_hbb_camera(size: int, box: tuple[int, int, int, int], distortion: float) -> None:
    mask = np.zeros((size, size), dtype=np.uint8)
    left, top, right, bottom = box
    mask[top:bottom, left:right] = 1
    pipeline = A.Compose(
        [A.OpticalDistortion(mode="camera", distort_range=(distortion, distortion), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["ids"]),
        seed=1,
    )

    result = pipeline(image=mask.copy(), mask=mask.copy(), bboxes=_rows([box]), ids=[0])

    warped = result["mask"]
    assert warped.shape == mask.shape
    assert warped.dtype == mask.dtype
    assert warped.max() == 1
    ys, xs = np.nonzero(warped)
    expected = [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]
    np.testing.assert_allclose(result["bboxes"], expected, rtol=0, atol=1e-4)
    assert result["ids"] == [0]


def _remap_filter_boxes() -> np.ndarray:
    # A subpixel interval, the last pixel and an interior box with deliberately repeated metadata.
    return _rows([[5.125, 2, 5.375, 4, 23], [15, 7, 16, 8, 24], [3, 1, 7, 4, 23]])


@pytest.mark.parametrize("check_each_transform", [True, False])
@pytest.mark.parametrize(("min_width", "first_kept"), [(0, 0), (0.5, 1), (2, 2)])
def test_remap_hbb_filtering_and_replay(check_each_transform: bool, min_width: float, first_kept: int) -> None:
    image = np.arange(128, dtype=np.uint8).reshape(8, 16)
    boxes = _remap_filter_boxes()
    ids = [10, 11, 12]
    pipeline = A.ReplayCompose(
        [A.OpticalDistortion(distort_range=(0, 0), p=1)],
        bbox_params=A.BboxParams(
            coord_format="pascal_voc",
            label_fields=["ids"],
            min_width=min_width,
            check_each_transform=check_each_transform,
        ),
        seed=137,
    )

    result = pipeline(image=image.copy(), bboxes=boxes.copy(), ids=ids.copy())
    record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"]), allow_nan=False))
    replayed = A.ReplayCompose.replay(record, image=image.copy(), bboxes=boxes.copy(), ids=ids.copy())

    for output in (result, replayed):
        np.testing.assert_array_equal(output["image"], image, strict=True)
        np.testing.assert_array_equal(output["bboxes"], boxes[first_kept:], strict=True)
        assert output["ids"] == ids[first_kept:]


def test_remap_hbb_normalized_leaf() -> None:
    # A direct call takes normalized horizontal boxes without a Compose processor.
    height, width = 32, 64
    left, top, right, bottom = 4, 2, 12, 8
    mask = np.zeros((height, width, 1), dtype=np.uint8)
    mask[top:bottom, left:right] = 1
    boxes = _rows([[left / width, top / height, right / width, bottom / height, 23]])
    transform = A.OpticalDistortion(mode="camera", distort_range=(0.25, 0.25), p=1)

    result = transform(image=mask.copy(), mask=mask, bboxes=boxes.copy())

    ys, xs = np.nonzero(result["mask"][..., 0])
    assert xs.size > 0
    expected = _rows([[xs.min() / width, ys.min() / height, (xs.max() + 1) / width, (ys.max() + 1) / height, 23]])
    assert not np.array_equal(expected, boxes)
    np.testing.assert_array_equal(result["bboxes"], expected)


def test_remap_hbb_normalized_leaf_identity_and_empty() -> None:
    image = np.arange(128, dtype=np.uint8).reshape(8, 16, 1)
    boxes = _remap_filter_boxes()
    boxes[:, :4] /= [16, 8, 16, 8]
    transform = A.OpticalDistortion(distort_range=(0, 0), p=1)
    original = boxes.copy()
    result = transform(image=image, bboxes=boxes)
    np.testing.assert_array_equal(boxes, original, strict=True)
    np.testing.assert_array_equal(result["bboxes"], original)
    empty_result = transform(image=image, bboxes=boxes[:0])
    np.testing.assert_array_equal(empty_result["bboxes"], original[:0], strict=True)

    pipeline = A.Compose(
        [transform],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["ids"]),
        seed=137,
    )
    empty = np.empty((0, 4), dtype=np.float32)
    output = pipeline(image=image, bboxes=empty, ids=[])
    np.testing.assert_array_equal(output["bboxes"], empty, strict=True)
    assert output["ids"] == []


@pytest.mark.parametrize("with_masks", [False, True])
def test_remap_hbb_bound_instances(with_masks: bool) -> None:
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    binding = ["bboxes", "keypoints", "masks"] if with_masks else ["bboxes", "keypoints"]
    pipeline = A.Compose(
        [A.GridDistortion(distort_range=(0, 0), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["ids"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=binding,
        seed=137,
    )
    instances = []
    for label, pos in [(11, 7), (12, 2)]:
        instance = {
            "bbox": _rows([pos, pos, pos + 1, pos + 1]),
            "bbox_labels": {"ids": label},
            "keypoints": _rows([[pos, pos]]),
        }
        if with_masks:
            mask = np.zeros_like(image)
            mask[pos, pos] = 1
            instance["mask"] = mask
        instances.append(instance)

    result = pipeline(image=image, instances=deepcopy(instances))

    assert len(result["instances"]) == 2
    for actual, expected in zip(result["instances"], instances, strict=True):
        assert actual["bbox_labels"] == expected["bbox_labels"]
        np.testing.assert_array_equal(actual["bbox"], expected["bbox"])
        np.testing.assert_array_equal(actual["keypoints"], expected["keypoints"])
        if with_masks:
            np.testing.assert_array_equal(actual["mask"], expected["mask"])


def test_identity_remap_preserves_fractional_obb():
    image = np.arange(72 * 128, dtype=np.uint8).reshape(72, 128)
    bboxes = np.array([[0.23, 0.28, 0.62, 0.44, 111.75, 23]], dtype=np.float32)
    pipeline = A.Compose(
        [A.OpticalDistortion(distort_range=(0, 0), p=1)],
        bbox_params=A.BboxParams(coord_format="albumentations", bbox_type="obb", label_fields=["labels"]),
    )

    result = pipeline(image=image, bboxes=bboxes, labels=[137])

    np.testing.assert_array_equal(result["image"], image)
    np.testing.assert_array_equal(result["bboxes"], bboxes)
    assert result["labels"] == [137]


def test_remap_refits_obb_to_warped_rotated_support():
    image = np.zeros((72, 128), dtype=np.uint8)
    mask = np.zeros_like(image)
    bbox = (22.0, 19.0, 18.0, 7.0, 33.0)
    corners = cv2.boxPoints((bbox[:2], bbox[2:4], bbox[4]))
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
    pipeline = A.Compose(
        [A.OpticalDistortion(distort_range=(0.25, 0.25), p=1)],
        bbox_params=A.BboxParams(coord_format="cxcywh", bbox_type="obb", label_fields=["labels"]),
        seed=137,
    )

    result = pipeline(image=image, mask=mask, bboxes=_rows([[*bbox, 23]]), labels=[137])

    assert not np.array_equal(result["mask"], mask)
    expected = cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero(result["mask"])))
    _assert_labeled_obb(result, expected)


@pytest.mark.parametrize(
    ("transform", "output_shape"),
    [
        pytest.param(A.RandomScale(scale_range=(-0.5, -0.5), p=1), (4, 6), id="random-scale"),
        pytest.param(A.LongestMaxSize(max_size=4), (3, 4), id="longest"),
    ],
)
def test_resize_uses_nonempty_target_shape(transform, output_shape):
    pipeline = A.Compose([transform], is_check_shapes=False)
    images = np.empty((0, 7, 11, 3), dtype=np.uint8)
    mask = np.zeros((9, 13), dtype=np.uint8)

    result = pipeline(images=images, mask=mask)

    assert result["images"].shape == images.shape
    assert result["mask"].shape == output_shape


@pytest.mark.parametrize("fit_output", [False, True])
@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
def test_affine_mixed_raster_sizes_match_individual_calls(fit_output, tensor):
    specs = {
        "image": ((), (11, 17)),
        "images": ((3,), (15, 21)),
        "mask": ((), (15, 21)),
        "masks": ((2,), (9, 12)),
        "volume": ((4,), (12, 19)),
        "mask3d": ((3,), (11, 17)),
        "volumes": ((2, 5), (8, 16)),
        "masks3d": ((3, 2), (10, 14)),
        "image_aux": ((), (13, 15)),
    }
    rng = np.random.default_rng(137)
    data = {}
    for name, (leading, shape) in specs.items():
        channels = 1 if name.startswith("mask") else 3
        array = rng.integers(0, 138, size=(*leading, *shape, channels), dtype=np.uint8)
        channel_axis = 1 if name in {"images", "masks", "volumes", "masks3d"} else 0
        data[name] = torch.from_numpy(np.moveaxis(array, -1, channel_axis).copy()) if tensor else array

    kwargs = {
        "rotate": (9, 29),
        "scale": (0.9, 1.2),
        "shear": {"x": (5, 13), "y": (-12, -3)},
        "translate_percent": {"x": (0.15, 0.25), "y": (-0.2, -0.1)},
        "fit_output": fit_output,
        "p": 1,
    }
    aliases = {"image_aux": "image"}
    pipeline = A.Compose(
        [A.Affine(**kwargs)], additional_targets=aliases, is_check_shapes=False, save_applied_params=True, seed=137
    )
    result = pipeline(**data)
    reconstructed = A.Compose.from_applied_transforms(
        json.loads(json.dumps(result["applied_transforms"], allow_nan=False)),
        additional_targets=aliases,
        is_check_shapes=False,
    )(**data)

    for name, array in data.items():
        canonical = aliases.get(name, name)
        standalone = A.Compose([A.Affine(**kwargs)], seed=137)(**{canonical: array})[canonical]
        for actual in (result[name], reconstructed[name]):
            if tensor:
                torch.testing.assert_close(actual, standalone, rtol=0, atol=0)
            else:
                np.testing.assert_array_equal(actual, standalone)


@pytest.mark.parametrize(
    ("translation", "mask_offset"),
    [
        ({"translate_percent": {"x": (0.25, 0.25), "y": (0, 0)}}, 3),
        ({"translate_px": {"x": (5, 5), "y": (0, 0)}}, 5),
    ],
    ids=["percent", "pixels"],
)
def test_affine_mixed_raster_translation_and_replay(translation, mask_offset):
    image = np.zeros((10, 20), dtype=np.uint8)
    mask = np.zeros((7, 12), dtype=np.uint8)
    image[2, 2] = mask[2, 2] = 137
    masks = np.empty((0,), dtype=np.uint8)
    pipeline = A.ReplayCompose([A.Affine(**translation, p=1)], is_check_shapes=False)

    result = pipeline(image=image, mask=mask, masks=masks)
    replayed = A.ReplayCompose.replay(result["replay"], image=image, mask=mask, masks=masks)

    for name, source, offset in (("image", image, 5), ("mask", mask, mask_offset)):
        expected = np.roll(source, offset, axis=1)
        np.testing.assert_array_equal(result[name], expected)
        np.testing.assert_array_equal(replayed[name], expected)
    np.testing.assert_array_equal(result["masks"], masks)
    np.testing.assert_array_equal(replayed["masks"], masks)

    with pytest.raises(SampledParamsError, match="requirements do not match target 'mask'"):
        A.ReplayCompose.replay(result["replay"], image=image, mask=mask[:, :-1], masks=masks)


def test_affine_shared_replay_preserves_the_annotation_frame():
    image = np.zeros((10, 20), dtype=np.uint8)
    pipeline = A.ReplayCompose(
        [A.Affine(translate_px={"x": (3, 3), "y": (0, 0)}, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        is_check_shapes=False,
    )
    replay = pipeline(image=image)["replay"]

    result = A.ReplayCompose.replay(replay, image=image, bboxes=_rows([(1, 2, 5, 7)]))
    np.testing.assert_allclose(result["bboxes"], [(4, 2, 8, 7)])

    with pytest.raises(SampledParamsError, match="requires aligned spatial targets"):
        A.ReplayCompose.replay(replay, image=image, mask=image[:, :-1])


@pytest.mark.parametrize(
    ("annotation", "value", "options"),
    [
        ("bboxes", _rows([(1, 1, 4, 4)]), {"bbox_params": A.BboxParams(coord_format="pascal_voc")}),
        ("keypoints", _rows([(1, 1)]), {"keypoint_params": A.KeypointParams(coord_format="xy")}),
        ("gradient", np.zeros((8, 12, 2), dtype=np.float32), {}),
    ],
    ids=["bboxes", "keypoints", "gradient"],
)
def test_affine_keeps_alignment_requirement_for_non_raster_targets(annotation, value, options):
    pipeline = A.Compose([A.Affine(p=1)], is_check_shapes=False, **options)
    data = {"image": np.zeros((8, 12), dtype=np.uint8), "mask": np.zeros((7, 9), dtype=np.uint8), annotation: value}
    with pytest.raises(SampledParamsError, match="requires aligned spatial targets"):
        pipeline(**data)


def _grid_elastic_mesh(result: dict[str, Any]) -> np.ndarray:
    params = result["replay"]["transforms"][0]["params"]
    return SampledParams.from_dict(params).params_for("image")["generated_mesh"]


def _assert_grid_elastic_mesh(
    mesh: np.ndarray,
    widths: tuple[int, ...],
    heights: tuple[int, ...],
    magnitude: int,
    context: str,
) -> dict[tuple[int, int], tuple[int, int]]:
    assert mesh.shape == (len(widths) * len(heights), 12)
    assert mesh.dtype == np.float32
    assert np.isfinite(mesh).all() and np.equal(mesh, np.rint(mesh)).all()

    vertices: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for left, top, right, bottom, *coords in mesh.astype(int).tolist():
        corners = ((left, top), (right, top), (right, bottom), (left, bottom))
        for source, dest in zip(corners, zip(coords[::2], coords[1::2], strict=True), strict=True):
            vertices.setdefault(source, []).append(dest)

    xs = sorted({x for x, _ in vertices})
    ys = sorted({y for _, y in vertices})
    conflict = next(((src, dest) for src, dest in vertices.items() if len(set(dest)) > 1), None)
    detail = f"{context}, grid={(len(xs) - 1, len(ys) - 1)}, {conflict=}"
    assert xs[0] == ys[0] == 0 and xs[-1] == sum(widths) and ys[-1] == sum(heights), detail
    assert sorted(np.diff(xs)) == sorted(widths) and sorted(np.diff(ys)) == sorted(heights), detail
    expected = [(x0, y0, x1, y1) for y0, y1 in pairwise(ys) for x0, x1 in pairwise(xs)]
    np.testing.assert_array_equal(mesh[:, :4], expected, err_msg=detail)
    assert len(vertices) == len(xs) * len(ys) and conflict is None, detail

    for (x, y), destinations in vertices.items():
        on_side = x in (0, xs[-1])
        on_end = y in (0, ys[-1])
        assert len(destinations) == (1 if on_side else 2) * (1 if on_end else 2), detail
        dx, dy = destinations[0]
        limit = 0 if on_side or on_end else magnitude
        assert max(abs(dx - x), abs(dy - y)) <= limit, detail
    return {source: destinations[0] for source, destinations in vertices.items()}


@pytest.mark.parametrize(
    ("grid", "widths", "heights", "magnitude", "calls"),
    [
        pytest.param((3, 2), (30,) * 3, (30,) * 2, 3, 1, id="issue"),
        pytest.param((3, 3), (30,) * 3, (20,) * 3, 3, 1, id="square"),
        pytest.param((5, 4), (80,) * 5, (82,) * 4, 6, 12, id="wide"),
        pytest.param((4, 5), (100,) * 4, (65, 65, 66, 66, 66), 6, 12, id="tall"),
        pytest.param((4, 4), (100,) * 4, (82,) * 4, 6, 12, id="control"),
        pytest.param((3, 2), (30, 31, 31), (30, 31), 3, 1, id="uneven"),
    ],
)
def test_grid_elastic_mesh_and_coverage(grid, widths, heights, magnitude, calls):
    pipeline = A.ReplayCompose([A.GridElasticDeform(grid, magnitude, p=1)], seed=137)
    row_boundaries = set()
    displacements = set()
    for call in range(calls):
        ones = np.ones((sum(heights), sum(widths)), dtype=np.uint8)
        if calls == 1:
            data = {"image": ones.copy(), "mask": ones.copy()}
        else:
            labels = np.zeros_like(ones)
            labels[31:241, 57:309] = 1
            data = {"image": labels.copy(), "masks": np.stack((ones, labels))}
        original = deepcopy(data)
        result = pipeline(**data)
        coverage = result["mask"] if calls == 1 else result["masks"][0]
        holes = coverage == 0
        context = f"{grid=} call {call + 1}, holes={holes.sum()}, interior={holes[5:-5, 5:-5].sum()}"
        vertices = _assert_grid_elastic_mesh(_grid_elastic_mesh(result), widths, heights, magnitude, context)
        assert_contract_values_equal(data, original)
        np.testing.assert_array_equal(coverage, ones, strict=True, err_msg=context)
        if ones.shape == (60, 90) and grid == (3, 2):
            assert (45, 20) not in vertices
            assert any(source != dest for source, dest in vertices.items())
        row_boundaries.add(tuple(sorted({y for _, y in vertices})))
        displacements.add(tuple((dx - x, dy - y) for (x, y), (dx, dy) in vertices.items()))

    if grid == (4, 5):
        assert len(row_boundaries) > 1
        assert len(displacements) > 1


def _grid_elastic_pipeline(compose: type[A.Compose]) -> A.Compose:
    return compose(
        [A.GridElasticDeform((3, 2), 3, interpolation=cv2.INTER_NEAREST)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["box_ids"]),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["point_ids"]),
        seed=137,
    )


def _assert_grid_elastic_targets(result: dict[str, Any], data: dict[str, np.ndarray]) -> None:
    mesh = _grid_elastic_mesh(result)
    vertices = _assert_grid_elastic_mesh(mesh, (30,) * 3, (30,) * 2, 3, "markers")
    destinations = [vertices[30, 30], vertices[60, 30]]
    for (x, y), source_x, marker in zip(destinations, (30, 60), (11, 23), strict=True):
        np.testing.assert_array_equal(result["image"][y, x], [source_x, 30, marker])
    np.testing.assert_array_equal(result["image"][..., -1], result["mask"])
    assert not np.array_equal(result["image"], data["image"])
    assert not np.array_equal(result["mask"], data["mask"])
    np.testing.assert_allclose(result["keypoints"], destinations, rtol=0, atol=1e-5)
    rows, cols = np.nonzero(result["mask"])
    support = [[cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]]
    np.testing.assert_allclose(result["bboxes"], support, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(result["point_ids"], [11, 23])
    np.testing.assert_array_equal(result["box_ids"], [137])


def test_grid_elastic_rectangular_replay(mocker):
    rows, cols = np.indices((60, 90), dtype=np.uint8)
    labels = np.zeros_like(rows)
    labels[15:45, 18:72] = 1
    labels[30, 30], labels[30, 60] = 11, 23
    data = {
        "image": np.stack((cols, rows, labels), axis=-1),
        "mask": labels.copy(),
        "keypoints": _rows([(30, 30), (60, 30)]),
        "point_ids": _rows([11, 23]),
        "bboxes": _rows([(18, 15, 72, 45)]),
        "box_ids": _rows([137]),
    }
    original = deepcopy(data)
    pipeline = _grid_elastic_pipeline(A.ReplayCompose)
    peer = _grid_elastic_pipeline(A.ReplayCompose)
    first = pipeline(**data)
    _assert_grid_elastic_targets(first, original)
    assert_contract_values_equal(first, peer(**deepcopy(original)))
    record = first["replay"]
    assert tuple(record["transforms"][0]["num_grid_xy"]) == (3, 2)
    snapshot = deepcopy(record)
    transported = json.loads(json.dumps(A.ReplayCompose.to_json_ready(record), allow_nan=False))
    outputs = {name: first[name] for name in data}
    sample = mocker.spy(A.GridElasticDeform, "sample_parameters")
    for saved in (record, transported):
        inputs = deepcopy(original)
        replayed = A.ReplayCompose.replay(saved, **inputs)
        np.testing.assert_array_equal(_grid_elastic_mesh(replayed), _grid_elastic_mesh(first), strict=True)
        assert_contract_values_equal({name: replayed[name] for name in data}, outputs)
        assert_contract_values_equal(inputs, original)
    sample.assert_not_called()
    mocker.stop(sample)
    second = pipeline(**data)
    assert_contract_values_equal(second, peer(**deepcopy(original)))
    assert not np.array_equal(_grid_elastic_mesh(first), _grid_elastic_mesh(second))
    assert_contract_values_equal(record, snapshot)
    assert_contract_values_equal(_grid_elastic_pipeline(A.Compose)(**data), outputs)

    direct = A.GridElasticDeform((3, 2), 3, interpolation=cv2.INTER_NEAREST)
    direct.set_random_seed(137)
    result = direct(image=data["image"], mask=data["mask"][..., None])
    params = SampledParams.from_dict(direct.get_applied_params())
    np.testing.assert_array_equal(params.params_for("image")["generated_mesh"], _grid_elastic_mesh(first))
    np.testing.assert_array_equal(result["image"], first["image"], strict=True)
    np.testing.assert_array_equal(result["mask"][..., 0], first["mask"], strict=True)
    assert_contract_values_equal(data, original)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(("shape", "grid"), [((5, 2), (3, 2)), ((2, 5), (2, 3))], ids=["zero-width", "zero-height"])
def test_grid_elastic_rectangular_recovery(mocker, strict, shape, grid):
    for invalid_grid, magnitude in [((0, 2), 3), ((3, 0), 3), ((3, 2), 0)]:
        with pytest.raises(ValueError, match="num_grid_xy" if magnitude else "magnitude"):
            A.GridElasticDeform(invalid_grid, magnitude, strict=strict)

    image = np.arange(10, dtype=np.uint8).reshape(*shape, 1)
    data = {"image": image, "mask": image % 2}
    original = deepcopy(data)
    pipeline = A.ReplayCompose([A.GridElasticDeform(grid, 1, strict=strict)], seed=137)
    perspective = mocker.spy(cv2, "getPerspectiveTransform")
    affine = mocker.spy(cv2, "getAffineTransform")
    result = pipeline(**data)
    mesh = _grid_elastic_mesh(result)
    assert mesh.shape == (6, 12)
    widths = mesh[:, 2] - mesh[:, 0]
    heights = mesh[:, 3] - mesh[:, 1]
    intervals = widths.reshape(2, 3) if grid == (3, 2) else heights.reshape(3, 2).T
    np.testing.assert_array_equal(np.sort(intervals[0]), [0, 1, 1])
    np.testing.assert_array_equal(intervals[0], intervals[1])

    # Both triangles of a split cell span the same source rectangle.
    nonempty = mesh[(widths > 0) & (heights > 0), :4]
    assert len(nonempty) == 4
    pieces = [call.args[0] for call in (*perspective.call_args_list, *affine.call_args_list)]
    fitted = {(*piece.min(axis=0), *piece.max(axis=0)) for piece in pieces}
    assert fitted == {tuple(rectangle) for rectangle in nonempty}
    mocker.stop(perspective)
    mocker.stop(affine)

    direct = A.GridElasticDeform(grid, 1, strict=strict)
    direct.set_random_seed(137)
    composed = A.Compose([A.GridElasticDeform(grid, 1, strict=strict)], seed=137)
    replay = A.ReplayCompose.replay(result["replay"], **data)
    np.testing.assert_array_equal(_grid_elastic_mesh(replay), mesh)
    for output in (direct(**data), composed(**data), replay):
        for name, value in original.items():
            assert output[name].shape == value.shape and output[name].dtype == value.dtype
            np.testing.assert_array_equal(output[name], result[name], strict=True)
    assert_contract_values_equal(data, original)


@pytest.mark.parametrize(
    ("shape", "grid", "seed", "repeated_vertex"),
    [
        pytest.param((5, 2), (3, 2), 0, (0, 3), id="left"),
        pytest.param((5, 2), (3, 2), 1, (2, 3), id="right"),
        pytest.param((2, 5), (2, 3), 137, (3, 0), id="top"),
        pytest.param((2, 5), (2, 3), 1, (3, 2), id="bottom"),
    ],
)
def test_grid_elastic_keeps_collapsed_edge_fixed(shape, grid, seed, repeated_vertex):
    pipeline = A.ReplayCompose([A.GridElasticDeform(grid, magnitude=1, p=1)], seed=seed)
    result = pipeline(image=np.ones(shape, dtype=np.uint8))
    mesh = _grid_elastic_mesh(result)
    assert mesh.shape == (6, 12)

    source = mesh[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 2)
    destination = mesh[:, 4:].reshape(-1, 2)
    # Two collapsed cells each contribute two corners, and two surviving cells contribute one each.
    assert np.count_nonzero(np.all(source == repeated_vertex, axis=1)) == 6
    height, width = shape
    x, y = source.T
    perimeter = (x == 0) | (x == width) | (y == 0) | (y == height)
    np.testing.assert_array_equal(destination[perimeter], source[perimeter])
    assert np.any(destination[~perimeter] != source[~perimeter])


@pytest.mark.parametrize(("shape", "grid"), [((5, 1), (3, 2)), ((1, 5), (2, 3))])
def test_grid_elastic_single_pixel_axis_has_no_interior_vertices(shape, grid):
    image = np.arange(5, dtype=np.uint8).reshape(shape)
    ones = np.ones(shape, dtype=np.uint8)
    pipeline = A.Compose([A.GridElasticDeform(grid, magnitude=1, p=1)], seed=0)
    result = pipeline(image=image.copy(), mask=ones.copy())
    np.testing.assert_array_equal(result["image"], image, strict=True)
    np.testing.assert_array_equal(result["mask"], ones, strict=True)


@pytest.mark.parametrize("legacy_replay", [False, True], ids=["sampled", "legacy-replay"])
def test_grid_elastic_shares_cell_matrices_across_targets(mocker, legacy_replay):
    image = np.arange(12 * 16, dtype=np.uint8).reshape(12, 16)
    mask = np.zeros_like(image)
    mask[2:9, 3:12] = 3
    data = {
        "image": image,
        "images": np.stack((image, image)),
        "mask": mask,
        "bboxes": _rows([(3, 2, 12, 9)]),
        "labels": [137],
        "keypoints": _rows([(4, 3), (8, 3), (8, 6), (12, 9)]),
    }
    pipeline = A.ReplayCompose(
        [A.GridElasticDeform((2, 2), 2, interpolation=cv2.INTER_NEAREST)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        seed=137,
    )
    fit_matrix = mocker.spy(cv2, "getPerspectiveTransform")

    if legacy_replay:
        params = {
            "generated_mesh": np.array(
                [
                    [0, 0, 8, 6, 0, 0, 8, 0, 7, 5, 0, 6],
                    [8, 0, 16, 6, 8, 0, 16, 0, 16, 6, 7, 5],
                    [0, 6, 8, 12, 0, 6, 7, 5, 8, 12, 0, 12],
                    [8, 6, 16, 12, 7, 5, 16, 6, 16, 12, 8, 12],
                ],
                dtype=np.float32,
            ),
            "shape": (12, 16, 1),
            "interpolation": cv2.INTER_NEAREST,
            "bbox_type": "hbb",
        }
        sample = mocker.spy(A.GridElasticDeform, "sample_parameters")
        result = _replay_with_params(pipeline, data, params)
        sample.assert_not_called()
    else:
        result = pipeline(**data)
        saved_params = result["replay"]["transforms"][0]["params"]["params"]
        assert saved_params["generated_mesh"].shape == (4, 12)

    np.testing.assert_array_equal(result["images"], np.stack((result["image"], result["image"])))
    assert result["image"][6, 7] == 120
    assert set(np.unique(result["mask"])) == {0, 3}
    assert cv2.boundingRect(result["mask"]) == (2, 2, 10, 7)
    np.testing.assert_array_equal(result["bboxes"], [[2, 2, 12, 9]])
    assert result["labels"] == [137]
    np.testing.assert_allclose(
        result["keypoints"],
        [[4.097561, 2.9268293], [7.529412, 2.3529413], [7, 5], [12.072727, 8.945455]],
        atol=1e-6,
    )
    assert fit_matrix.call_count == 4


def test_grid_elastic_maps_a_collinear_cell_as_its_remaining_triangle():
    image = np.arange(1, 65, dtype=np.uint8).reshape(8, 8)
    data = {"image": image, "keypoints": _rows([(0, 4), (6, 2)])}
    pipeline = A.ReplayCompose(
        [A.GridElasticDeform((2, 2), 2, interpolation=cv2.INTER_NEAREST)],
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )
    # Three destination corners lie on the top edge. The second cell has no source area.
    mesh = np.array(
        [
            [0, 0, 8, 8, 0, 0, 8, 0, 4, 0, 0, 8],
            [3, 1, 3, 4, 0, 0, 3, 0, 3, 3, 0, 3],
        ],
        dtype=np.float32,
    )

    result = _replay_with_params(pipeline, data, {"generated_mesh": mesh, "shape": (8, 8, 1)})

    rows, cols = np.indices(image.shape)
    assert not result["image"][cols > 5 - rows // 2].any()
    assert set(np.unique(result["image"][result["image"] > 0])) <= set(image.ravel().tolist())
    # The lower-left source triangle (0, 0), (8, 8), (0, 8) lands on (0, 0), (4, 0), (0, 8).
    np.testing.assert_allclose(result["keypoints"][0], (0, 4), atol=1e-6)
    # The other triangle is flat on the top edge.
    assert result["keypoints"][1][1] == 0


@pytest.mark.parametrize(
    ("grid", "magnitude", "side"),
    [
        pytest.param((4, 4), 40, 224, id="concave"),
        pytest.param((10, 10), 10, 100, id="collinear"),
        pytest.param((8, 8), 8, 64, id="folded"),
    ],
)
def test_grid_elastic_covers_the_frame_with_any_cell_shape(grid, magnitude, side):
    ones = np.ones((side, side), dtype=np.uint8)
    pipeline = A.Compose([A.GridElasticDeform(grid, magnitude, p=1)], seed=137, strict=True)

    for _ in range(50):
        result = pipeline(image=ones, mask=ones)

        np.testing.assert_array_equal(result["mask"], ones)
        np.testing.assert_array_equal(result["image"], ones)


@pytest.mark.parametrize("reflex", range(4))
@pytest.mark.parametrize("turned", [False, True], ids=["straight", "reflex"])
def test_grid_elastic_split_cell_keeps_keypoints_with_pixels(reflex, turned):
    corners = np.array([(0, 0), (40, 0), (40, 40), (0, 40)], dtype=np.float32)
    destination = corners.copy()
    # Pull one corner to the other diagonal (straight) or past it (reflex).
    destination[reflex] += (np.array((20, 20)) - corners[reflex]) * (1.5 if turned else 1)
    mesh = np.array([[0, 0, 40, 40, *destination.ravel()]], dtype=np.float32)
    points = np.array([(10, 6), (30, 12), (28, 34), (8, 27)], dtype=np.float32)
    image = np.zeros((40, 40), dtype=np.uint8)
    for value, (x, y) in enumerate(points.astype(int), start=1):
        image[y - 2 : y + 3, x - 2 : x + 3] = value * 50

    warped = fgeometric.distort_image(image, mesh, cv2.INTER_NEAREST)
    moved = fgeometric.distort_image_keypoints(points, mesh, image.shape)

    np.testing.assert_array_equal([warped[y, x] for x, y in np.rint(moved).astype(int)], [50, 100, 150, 200])


def test_grid_elastic_warps_bbox_masks_on_wide_images():
    image = np.zeros((16, 640, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[2:6, 32:64] = 1
    transform = A.Compose(
        [A.GridElasticDeform((2, 2), 2)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        seed=137,
    )

    result = transform(image=image, mask=mask, bboxes=_rows([(32, 2, 64, 6)]))

    assert result["mask"].shape == mask.shape
    x, y, width, height = cv2.boundingRect(result["mask"])
    np.testing.assert_allclose(result["bboxes"], [[x, y, x + width, y + height]], atol=1e-5)


@pytest.mark.parametrize(
    ("px", "pixel", "pad_width"),
    [
        pytest.param((-3, -4, -3, -4), (3, 4), ((0, 0), (0, 0)), id="single-pixel"),
        pytest.param(-64, (3, 4), ((0, 0), (0, 0)), id="symmetric-overcrop"),
        pytest.param((-64, -64, 3, 2), (6, 0), ((0, 3), (2, 0)), id="one-sided-overcrop-with-pad"),
    ],
)
def test_crop_and_pad_to_single_pixel_maps_annotations(px, pixel, pad_width):
    image = np.arange(7 * 9, dtype=np.uint8).reshape(7, 9)
    mask = image % 4
    pipeline = A.ReplayCompose(
        [A.CropAndPad(px=px, keep_size=False, fill=37, fill_mask=7, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )
    y, x = pixel
    data = {"image": image, "mask": mask, "bboxes": _rows([(0, 0, 9, 7)]), "keypoints": _rows([(x, y)])}

    result = pipeline(**data)

    np.testing.assert_array_equal(result["image"], np.pad(image[y : y + 1, x : x + 1], pad_width, constant_values=37))
    np.testing.assert_array_equal(result["mask"], np.pad(mask[y : y + 1, x : x + 1], pad_width, constant_values=7))
    pad_top, pad_left = pad_width[0][0], pad_width[1][0]
    np.testing.assert_allclose(result["bboxes"], [[pad_left, pad_top, pad_left + 1, pad_top + 1]], atol=1e-6)
    np.testing.assert_array_equal(result["keypoints"], [[pad_left, pad_top]])
    replayed = A.ReplayCompose.replay(result["replay"], **data)
    for target in data:
        np.testing.assert_array_equal(replayed[target], result[target])


def test_large_asymmetric_padding_preserves_fill_and_annotation_offsets():
    image = np.arange(5 * 8, dtype=np.uint8).reshape(5, 8)
    mask = image % 4
    pipeline = A.Compose(
        [A.Pad(padding=(137, 3, 11, 79), fill=37, fill_mask=7, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )

    result = pipeline(image=image, mask=mask, bboxes=_rows([(1, 1, 4, 4)]), keypoints=_rows([(1.25, 2.5)]))

    pad_width = ((3, 79), (137, 11))
    np.testing.assert_array_equal(result["image"], np.pad(image, pad_width, constant_values=37))
    np.testing.assert_array_equal(result["mask"], np.pad(mask, pad_width, constant_values=7))
    np.testing.assert_allclose(result["bboxes"], [[138, 4, 141, 7]], atol=1e-5)
    np.testing.assert_array_equal(result["keypoints"], [[138.25, 5.5]])


def test_affine_near_zero_axis_scale_preserves_subpixel_annotations():
    image = np.arange(5 * 9, dtype=np.uint8).reshape(5, 9)
    mask = image % 4
    scale_x = 1 / 256
    pipeline = A.Compose(
        [
            A.Affine(
                scale={"x": (scale_x, scale_x), "y": (1, 1)},
                keep_ratio=False,
                interpolation=cv2.INTER_NEAREST,
                fill=37,
                fill_mask=7,
                p=1,
            ),
        ],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )

    result = pipeline(image=image, mask=mask, bboxes=_rows([(0, 0, 9, 5)]), keypoints=_rows([(3.25, 1.25)]))

    expected_image = np.full_like(image, 37)
    expected_mask = np.full_like(mask, 7)
    expected_image[:, 4] = image[:, 4]
    expected_mask[:, 4] = mask[:, 4]
    np.testing.assert_array_equal(result["image"], expected_image)
    np.testing.assert_array_equal(result["mask"], expected_mask)
    np.testing.assert_allclose(result["bboxes"], [[4.5 - 4.5 * scale_x, 0, 4.5 + 4.5 * scale_x, 5]], atol=1e-6)
    np.testing.assert_allclose(result["keypoints"], [[4 - 0.75 * scale_x, 1.25]], atol=1e-6)


@pytest.mark.parametrize(("keep_size", "output_shape"), [(True, (1, 3)), (False, (2, 2))])
def test_strong_perspective_on_single_row_frame_keeps_targets_aligned(keep_size, output_shape):
    mask = np.array([[1, 2, 3]], dtype=np.uint8)
    image = mask * 17
    pipeline = A.Compose(
        [
            A.Perspective(
                scale=(2, 2),
                keep_size=keep_size,
                interpolation=cv2.INTER_NEAREST,
                fill=119,
                fill_mask=7,
                p=1,
            ),
        ],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        seed=137,
    )

    result = pipeline(
        image=image, mask=mask, bboxes=_rows([(0, 0, 3, 1)]), labels=[137], keypoints=_rows([(0.5, 0.25)])
    )

    assert result["image"].shape == result["mask"].shape == output_shape
    assert result["image"].dtype == result["mask"].dtype == np.uint8
    assert set(np.unique(result["mask"])) <= {1, 2, 3, 7}
    assert np.any(result["mask"] != 7)
    np.testing.assert_array_equal(result["image"], result["mask"] * 17)
    height, width = output_shape
    boxes = result["bboxes"]
    assert boxes.shape == (1, 4)
    assert ((boxes >= 0) & (boxes <= [width, height, width, height])).all()
    assert (boxes[:, :2] < boxes[:, 2:]).all()
    assert result["labels"] == [137]
    points = result["keypoints"]
    assert points.shape == (1, 2)
    assert ((points >= -0.5) & (points <= [width - 0.5, height - 0.5])).all()


@pytest.mark.parametrize("bbox_type", ["hbb", "obb"])
@pytest.mark.parametrize("check_each_transform", [False, True])
def test_crop_removes_all_annotations_and_label_fields(bbox_type, check_each_transform):
    image = np.zeros((9, 13), dtype=np.uint8)
    boxes = np.array([[1, 1, 3, 3], [3, 2, 5, 4]], dtype=np.float32)
    if bbox_type == "obb":
        boxes = np.column_stack((boxes, np.array([27, -33], dtype=np.float32)))
    pipeline = A.Compose(
        [A.Crop(x_min=8, y_min=5, x_max=13, y_max=9, p=1)],
        bbox_params=A.BboxParams(
            coord_format="pascal_voc",
            bbox_type=bbox_type,
            label_fields=["box_labels", "box_scores"],
            check_each_transform=check_each_transform,
        ),
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["point_labels"],
            label_mapping={},
            check_each_transform=check_each_transform,
        ),
    )

    result = pipeline(
        image=image,
        bboxes=boxes,
        box_labels=["left", "right"],
        box_scores=np.array([0.25, 0.75], dtype=np.float32),
        keypoints=np.array([[2, 2], [4, 3]], dtype=np.float32),
        point_labels=[137, 139],
    )

    assert result["bboxes"].shape == (0, boxes.shape[1])
    assert result["keypoints"].shape == (0, 2)
    assert result["box_labels"] == []
    assert len(result["box_scores"]) == 0
    assert result["point_labels"] == []


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"rotate": (10, 10)},
        {"rotate": (-42, -42)},
        {"scale": (0.5, 0.5)},
        {"scale": (1.3, 0.7)},
        {"shear": {"x": (14, 14), "y": (0, 0)}},
        {"rotate": (27, 27), "scale": (0.8, 0.8), "shear": (5, 5), "translate_px": (7, 7)},
    ],
)
@pytest.mark.parametrize("shape", [(64, 64), (101, 77)])
def test_affine_fit_output_boxes_follow_transformed_corners(shape, params):
    corners = np.array([[20, 30], [29, 30], [29, 39], [20, 39]], dtype=np.float32)
    transform = A.Compose(
        [A.Affine(**params, fit_output=True, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )

    result = transform(
        image=np.zeros((*shape, 1), np.uint8),
        bboxes=np.array([[20, 30, 29, 39]], dtype=np.float32),
        keypoints=corners - 0.5,
    )

    moved = result["keypoints"] + 0.5
    np.testing.assert_allclose(result["bboxes"][0], [*moved.min(axis=0), *moved.max(axis=0)], atol=1e-4)


@pytest.mark.parametrize(("angle", "turns"), [(0, 0), (90, 1), (180, 2), (270, 3)])
def test_affine_fit_output_right_angles_keep_every_pixel(angle, turns):
    image = np.random.default_rng(137).integers(0, 256, (64, 95, 3), np.uint8)

    result = A.Compose([A.Affine(rotate=(angle, angle), fit_output=True, p=1)])(image=image)

    np.testing.assert_array_equal(result["image"], np.rot90(image, turns))


def test_affine_fit_output_grows_for_a_fraction_of_a_pixel():
    transform = A.Compose(
        [A.Affine(scale=(1.00001, 1.00001), fit_output=True, p=1)],
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )

    result = transform(image=np.zeros((64, 64, 1), np.uint8), keypoints=np.array([[-0.5, 20]], np.float32))

    assert result["image"].shape == (65, 65, 1)
    assert len(result["keypoints"]) == 1
