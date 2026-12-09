"""Boxes and keypoints of border copies must land on the pixels that the border mode copies."""

import contextlib
from typing import Any

import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.geometric import functional as fgeometric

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
